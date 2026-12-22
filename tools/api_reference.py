"""The reference of the public API of dyna_jax, generated from the docstrings (task T13.5, decision
``docs/decisions/2026-12-11-reference-docs.md``).

    ~/venv-dyna-jax/bin/python tools/api_reference.py [--out DOSSIER] [--html]

Writes, in ``docs/reference/`` by default (ignored by git, like ``docs/graph/``): ``index.md`` (the ten packages of
``dyna_jax.__all__``, the first sentence of each docstring and its names) and one page ``<paquet>.md`` per package.
The docstrings are in the numpydoc format (task MD6, ``docs/decisions/2026-12-16-hover-docstrings.md``): ``Parameters``,
``Returns`` and ``Raises`` become lists, ``Examples`` a Python block.
For each name of ``__all__``, in its order: an anchor ``<paquet>.<nom>``, its nature, its place (``file:line``), its
signature (the fields and defaults of a NamedTuple or a dataclass, the base of an exception), its docstring, its
public methods, properties and class methods (anchors ``<paquet>.<nom>.<membre>``), its value and its ``#:`` comment
when it is a constant. A module of ``elements`` gets its docstring and the public names it defines (anchors
``<paquet>.<module>.<nom>``).

Backquoted names of the docstrings become links when they resolve (``Setup.build``, ``model.Setup.build``,
``dj.model.Setup``); the others stay as they are. ``--html`` also writes an HTML page per Markdown page, with
``markdown-it-py`` when it imports; without it the option stops with a message (no silent fallback).

Only the standard library is needed for the Markdown. The pages are deterministic: the one variable line is the
commit (``git rev-parse --short HEAD``, or ``unknown`` outside git).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import os
import re
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: A value of a constant is shown up to this many characters.
VALUE_LIMIT = 200
#: The public members of a class: the names of the protocol of JAX are public although they start with ``tree_``.
PROTOCOL = ("tree_flatten", "tree_unflatten")
TITLES = {"analysis": "Analyses", "assembly": "Assembly", "doe": "Design of experiments", "elements": "Elements",
          "exchange": "Exchange (reading and writing files)", "integrators": "Integrators (Diffrax)",
          "linalg": "Linear algebra", "model": "Model", "reduction": "Reduction", "view": "Viewer"}
_DOUBLE = re.compile(r"``([^`]+)``")
_GUIDE = re.compile(r"``(docs/guide/[\w-]+\.md(?:#[\w-]+)?)``")
_SINGLE = re.compile(r"(?<!`)`([A-Za-z_][\w.]*)(\(\))?`(?!`)")
_RULE = re.compile(r"^\s*-{3,}\s*$")


def _import_dyna_jax():
    """The dyna_jax of this tree (first on the path), on the CPU: the editable install of the main clone is not used."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path[:0] = [str(ROOT)]
    import dyna_jax  # noqa: PLC0415
    return dyna_jax


def _commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _is_record(obj):
    return inspect.isclass(obj) and (dataclasses.is_dataclass(obj)
                                     or (issubclass(obj, tuple) and hasattr(obj, "_fields")))


def _kind(obj):
    if isinstance(obj, types.ModuleType):
        return "module"
    if inspect.isclass(obj):
        if issubclass(obj, BaseException):
            return "exception"
        return "record" if _is_record(obj) else "class"
    if inspect.isroutine(obj):
        return "function"
    return "constant"


def _location(obj):
    try:
        target = inspect.unwrap(obj)
        path = Path(inspect.getsourcefile(target)).resolve()
        return f"{path.relative_to(ROOT)}:{inspect.getsourcelines(target)[1]}"
    except (TypeError, OSError, ValueError):
        return None


def _signature(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _module_file(package_init, name):
    """The file that defines ``name`` at the top level of a package: the package's ``__init__.py`` re-exports it
    (``from dyna_jax.analysis.transient import SCHEMES``), a chain followed until the assignment."""
    current = package_init
    for _ in range(10):
        for node in ast.parse(current.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and any((a.asname or a.name) == name for a in node.names):
                parts = node.module.split(".") if node.module else []
                base = current.parent if node.level == 1 else ROOT
                target = base.joinpath(*parts) if node.level == 1 else ROOT.joinpath(*parts)
                file = target.with_suffix(".py") if target.with_suffix(".py").is_file() else target / "__init__.py"
                if file.is_file():
                    current = file
                    break
        else:
            return current
    return current


def _comment_of(file, name):
    """The ``#:`` lines right above the assignment of ``name`` in ``file`` (None when there is none)."""
    lines = file.read_text(encoding="utf-8").splitlines()
    for node in ast.parse("\n".join(lines)).body:
        targets = [n.id for t in (node.targets if isinstance(node, ast.Assign) else [])
                   for n in ast.walk(t) if isinstance(n, ast.Name)]
        if name in targets:
            comment, index = [], node.lineno - 2
            while index >= 0 and lines[index].lstrip().startswith("#:"):
                comment.insert(0, lines[index].lstrip()[2:].strip())
                index -= 1
            return " ".join(comment) or None
    return None


def _public_names(module):
    """The public names a module defines (its functions, classes and assignments, not what it imports)."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
    return sorted({n for n in names if not n.startswith("_") and hasattr(module, n)})


def _members(cls):
    """The public methods, properties and class methods a class defines itself."""
    found = []
    for name, value in vars(cls).items():
        if name.startswith("_") and name not in PROTOCOL:
            continue
        if isinstance(value, (property, classmethod, staticmethod)) or inspect.isfunction(value):
            found.append((name, value))
    return found


#: The sections of a numpydoc docstring (task MD6): ``Parameters``, ``Attributes`` and ``Raises`` list their entries,
#: ``Returns`` too, ``Examples`` is code.
_ENTRIES = ("Parameters", "Attributes", "Returns", "Raises")
#: Stands for the fence of a code block while the double backquotes are converted.
_FENCE = "\x00"


def _convert(doc, linker):
    """A docstring as Markdown: a rule under a title makes it bold; in the sections of a numpydoc docstring
    (`_ENTRIES`) each entry ``name : type`` is a list item with its text under it, and
    ``Examples`` is a Python block; double backquotes become single ones, a backquoted name that resolves becomes a
    link. Nothing else changes."""
    if not doc:
        return ""
    lines, out, i, section, code = doc.splitlines(), [], 0, None, False
    while i < len(lines):
        line = lines[i]
        if i + 1 < len(lines) and line.strip() and _RULE.match(lines[i + 1]):
            if code:
                out.append(_FENCE)
                code = False
            section = line.strip()
            out += [f"**{section}**", ""]
            if section == "Examples":
                out.append(_FENCE + "python")
                code = True
            i += 2
            continue
        if code:
            out.append(line[4:] if line.startswith((">>> ", "... ")) else line)
        elif section in _ENTRIES and line.strip() and not line.startswith(" "):
            name, _, kind = line.partition(" : ")
            out.append(f"- **{name.strip().replace('*', chr(92) + '*')}**" + (f" ({kind.strip()})" if kind else ""))
        elif section in _ENTRIES and line.strip():
            out.append("  " + (line[4:] if line.startswith("    ") else line.strip()))
        else:
            out.append(line)
        i += 1
    if code:
        out.append(_FENCE)
    text = "\n".join(out)

    def link(match):
        anchor = linker.resolve(match.group(1))
        if anchor is None:
            return match.group(0)
        return f"[{match.group(1)}{match.group(2) or ''}]({anchor.split('.', 1)[0]}.md#{anchor})"

    def prose(part):
        part = _GUIDE.sub(lambda m: f"[{m.group(1)}](../guide/{m.group(1)[len('docs/guide/'):]})", part)
        return _SINGLE.sub(link, _DOUBLE.sub(lambda m: f"`{m.group(1)}`", part))

    parts = text.split(_FENCE)
    parts[0::2] = [prose(part) for part in parts[0::2]]
    return "```".join(parts)


class Linker:
    """Resolves a backquoted name of a docstring to an anchor: ``name`` of the current package, ``Class.member``,
    ``pkg.name``, ``dj.pkg.name`` (the ``dj.`` is dropped first)."""

    def __init__(self):
        self.anchors = set()
        self.current = None

    def resolve(self, text):
        if text.startswith("dj."):
            text = text[3:]
        options = [text] if self.current is None else [f"{self.current}.{text}", text]
        return next((a for a in options if a in self.anchors), None)


class Reference:
    def __init__(self, dj):
        self.dj = dj
        self.linker = Linker()
        #: the packages of ``dj.__all__`` (its functions, ``dj.log``, have the docstring of their own module)
        self.packages = [p for p in dj.__all__ if isinstance(getattr(dj, p), types.ModuleType)]
        self.init = {p: ROOT / "dyna_jax" / p / "__init__.py" for p in self.packages}

    def anchors_of(self, package, name, obj):
        """The anchors a name owns: the name, its members (class, module)."""
        base = f"{package}.{name}"
        found = [base]
        if inspect.isclass(obj):
            found += [f"{base}.{m}" for m, _ in _members(obj)]
        if isinstance(obj, types.ModuleType):
            found += [f"{base}.{m}" for m in _public_names(obj)]
        return found

    def build(self):
        for package in self.packages:
            module = getattr(self.dj, package)
            self.linker.anchors.add(package)
            for name in module.__all__:
                self.linker.anchors.update(self.anchors_of(package, name, getattr(module, name)))
        commit = _commit()
        pages = {}
        index = [f"# dyna_jax reference (commit {commit})", "",
                 "Generated by `tools/api_reference.py` from the docstrings: do not edit it by hand.", ""]
        for package in self.packages:
            module = getattr(self.dj, package)
            first = (inspect.getdoc(module) or "").split(". ")[0].strip()
            names = ", ".join(f"[`{n}`]({package}.md#{package}.{n})" for n in module.__all__)
            index += [f"## [{package}]({package}.md) - {TITLES.get(package, package)}", "", first + ".", "",
                      f"Names: {names}", ""]
            self.linker.current = package
            pages[f"{package}.md"] = self._page(package, module, commit)
        pages["index.md"] = "\n".join(index).rstrip() + "\n"
        return pages

    def _page(self, package, module, commit):
        lines = [f"# dyna_jax.{package}", "", f"<!-- commit {commit} -->", "",
                 _convert(inspect.getdoc(module), self.linker), ""]
        for name in module.__all__:
            lines += self._entry(f"{package}.{name}", name, getattr(module, name), self.init[package])
        return "\n".join(lines).rstrip() + "\n"

    def _entry(self, anchor, name, obj, source):
        """The section of one name: ``source`` is the file that holds the ``#:`` comment of a constant."""
        kind = _kind(obj)
        lines = [f'<a id="{anchor}"></a>', "", f"## `{name}`", "", f"Nature: {kind}.", ""]
        where = _location(obj)
        if where:
            lines += [f"Place: `{where}`.", ""]
        if kind == "constant":
            value = repr(obj)
            lines += [f"Value: `{value[:VALUE_LIMIT] + ('...' if len(value) > VALUE_LIMIT else '')}`.", ""]
            comment = _comment_of(_module_file(source, name), name)
            lines += [_convert(comment, self.linker) if comment else "No `#:` comment above the assignment.", ""]
            return lines
        if kind == "module":
            lines += [_convert(inspect.getdoc(obj), self.linker), ""]
            for member in _public_names(obj):
                value = getattr(obj, member)
                lines += self._member(f"{anchor}", member, value, Path(obj.__file__))
            return lines
        if kind == "record":
            fields = obj._fields if hasattr(obj, "_fields") else [f.name for f in dataclasses.fields(obj)]
            defaults = (obj._field_defaults if hasattr(obj, "_fields") else
                        {f.name: f.default for f in dataclasses.fields(obj) if f.default is not dataclasses.MISSING})
            lines += ["Fields:", ""] + [f'- <a id="{anchor}.{f}"></a>`{f}`' + (f" = {defaults[f]!r}" if f in defaults
                                                                              else "") for f in fields]
            lines.append("")
        if kind == "exception":
            lines += [f"Base: `{obj.__bases__[0].__name__}`.", ""]
        signature = _signature(obj) if kind != "exception" else None
        if signature is not None:
            lines += ["```python", f"{name}{signature}", "```", ""]
        elif kind != "exception":
            lines += ["No signature readable by `inspect`.", ""]
        lines += [_convert(inspect.getdoc(obj), self.linker), ""]
        if kind in ("class", "record"):
            for member, value in _members(obj):
                lines += self._member(anchor, member, value)
        return lines

    def _member(self, owner, member, value, source=None):
        anchor = f"{owner}.{member}"
        if isinstance(value, property):
            return [f'<a id="{anchor}"></a>', "", f"### `{member}` (property)", "",
                    _convert(inspect.getdoc(value.fget), self.linker), ""]
        if source is not None and not inspect.isroutine(value) and not inspect.isclass(value):
            text = repr(value)
            comment = _comment_of(source, member)
            lines = [f'<a id="{anchor}"></a>', "", f"### `{member}` (constant)", "",
                     f"Value: `{text[:VALUE_LIMIT]}`.", ""]
            return lines + ([_convert(comment, self.linker), ""] if comment else [])
        func = value.__func__ if isinstance(value, (classmethod, staticmethod)) else value
        lines = [f'<a id="{anchor}"></a>', "", f"### `{member}`", ""]
        signature = _signature(func)
        if signature is not None:
            lines += ["```python", f"{member}{signature}", "```", ""]
        return lines + [_convert(inspect.getdoc(func), self.linker), ""]


def write(out, pages, html):
    out.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    if not html:
        return
    try:
        from markdown_it import MarkdownIt  # noqa: PLC0415
    except ImportError:
        raise SystemExit("--html needs markdown-it-py, which is optional: the Markdown pages are written without it. "
                         "To get the HTML pages, install markdown-it-py in ~/venv-dyna-jax, then run again.")
    renderer = MarkdownIt("commonmark", {"html": True}).enable("table")
    for name, text in pages.items():
        # the links to the pages only: a path or an anchor quoted in a docstring keeps its .md
        body = renderer.render(re.sub(r"\]\(([\w.]+?)\.md(#[^)\s]*)?\)", r"](\1.html\2)", text))
        page = (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>dyna_jax {name[:-3]}</title>'
                f"</head>\n<body>\n{body}</body></html>\n")
        (out / (name[:-3] + ".html")).write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the reference of the public API from the docstrings.")
    parser.add_argument("--out", default=str(ROOT / "docs" / "reference"), help="the folder of the pages")
    parser.add_argument("--html", action="store_true", help="also write HTML pages (markdown-it-py)")
    args = parser.parse_args(argv)
    pages = Reference(_import_dyna_jax()).build()
    write(Path(args.out), pages, args.html)
    print(f"{len(pages)} pages written in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
