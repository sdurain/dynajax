"""Inventory the public definitions of dyna_jax and flag duplicate bodies, aliases and simple delegation candidates;
keep the index of the API audit, ``docs/api-audit/README.md``.

Only the Python standard library is needed. This is a structural aid; semantic review is still required.

* With no option it prints the inventory as JSON: the counts, the exports, the public names, the identical bodies,
  the public aliases and the delegations to read. ``--strict`` fails on identical nontrivial bodies or public
  assignment aliases. Delegations are informational: composition and backend adapters can have distinct contracts.
* ``--index`` writes, between the two markers of ``docs/api-audit/README.md`` (`BEGIN`, `END`) and nowhere else, the
  counts of the audit of this tree and the index of its entries: one file per change,
  ``docs/api-audit/<YYYY-MM-DD>-<subject>.md``, that begins with its heading ``## <title> (<task>) - <D Month YYYY>``
  (the task and the date optional; the date, when given, that of the file). ``--check-index`` fails, saying why,
  when the index there is not what ``--index`` would write (run by tools/check.sh, and by the precheck of the
  development repository): an entry added without the index, a public definition added without the counts. The
  counts are never written by hand (decision docs/decisions/2026-12-03-shared-docs.md).
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

#: The folder of the audit, relative to the project.
AUDIT = Path("docs") / "api-audit"
README = "README.md"
BEGIN = "<!-- begin of the index: written by tools/audit_api.py --index, not by hand -->"
END = "<!-- end of the index -->"
#: The name of an entry: its date, then its subject (the branch of its task, or a few words of its title).
ENTRY = re.compile(r"^(\d{4}-\d{2}-\d{2})-[a-z0-9][a-z0-9._-]*\.md$")
#: Its first line: ``# `` or ``## ``, a title, the task in parentheses and the date, both optional.
HEADING = re.compile(r"^##? (?P<title>.+?)(?: \((?P<task>[A-Z]+\d+(?:\.\d+)?(?:, [A-Z]+\d+(?:\.\d+)?)*)\))?"
                     r"(?: - (?P<date>\d{1,2} [A-Z][a-z]+ \d{4}))?$")


def definitions(tree, prefix=""):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                yield prefix + node.name, node
        elif isinstance(node, ast.ClassDef):
            yield from definitions(node, prefix + node.name + ".")


def classes(tree, prefix=""):
    """The qualified names of the classes of a module, nested ones included (not counted as definitions)."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield prefix + node.name
            yield from classes(node, prefix + node.name + ".")


def _module(relative: str) -> str:
    """``dyna_jax/analysis/static.py`` -> ``dyna_jax.analysis.static``; a package is its ``__init__``."""
    parts = Path(relative).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _private(dotted: str) -> bool:
    return any(part.startswith("_") for part in dotted.split("."))


def audit(project):
    package = project / "dyna_jax"
    if not (package / "__init__.py").is_file():
        raise ValueError(f"No dyna_jax package under {project}")
    bodies = defaultdict(list)
    exports, aliases, delegates = {}, [], []
    found = []                                  # (module, qualified name) of every function and class
    count = 0
    files = sorted(package.rglob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(), filename=str(path))
        relative = str(path.relative_to(project))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        exports[relative] = ast.literal_eval(node.value)
                    elif (isinstance(target, ast.Name) and not target.id.startswith("_")
                          and isinstance(node.value, ast.Name)):
                        aliases.append({"location": f"{relative}:{node.lineno}",
                                        "alias": target.id, "target": node.value.id})
        found += [(_module(relative), name) for name in classes(tree)]
        for name, node in definitions(tree):
            count += 1
            found.append((_module(relative), name))
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    body = body[1:]
            location = {"name": name, "location": f"{relative}:{node.lineno}"}
            if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call):
                delegates.append({**location, "expression": ast.unparse(body[0].value)})
            normalized = ast.Module(body=body, type_ignores=[])
            # Trivial properties and constructor boilerplate are not evidence of duplicate algorithms.
            if sum(1 for _ in ast.walk(normalized)) >= 16:
                bodies[ast.dump(normalized, include_attributes=False)].append(location)
    return {"modules_reviewed": len(files), "public_definitions_reviewed": count,
            "exports": exports, "public_names": public_names(exports, found),
            "identical_bodies": [locations for locations in bodies.values() if len(locations) > 1],
            "public_aliases": aliases, "delegations_to_review": delegates}


def public_names(exports: dict, found: list) -> list[str]:
    """The names a user reaches: every entry of an ``__all__``, qualified by its module; every public definition of a
    public module (no part of its path private), qualified by that module; and the public definitions (a method too)
    of a name that the ``__all__`` of an enclosing package exports, qualified by that package, wherever they are
    defined. A move between private modules of what a package exports changes none of them; a name added, removed or
    renamed changes them (tools/precheck.py compares them between main and a branch)."""
    exported = defaultdict(set)                 # a name -> the packages whose __all__ holds it
    names = set()
    for relative, listed in exports.items():
        module = _module(relative)
        for name in listed:
            names.add(f"{module}.{name}")
            if relative.endswith("__init__.py"):
                exported[name].add(module)
    for module, qualified in found:
        if _private(qualified):
            continue
        if not _private(module):
            names.add(f"{module}.{qualified}")
        top = qualified.split(".")[0]
        for package in exported.get(top, ()):
            if module == package or module.startswith(package + "."):
                names.add(f"{package}.{qualified}")
    return sorted(names)


# ------------------------------------------------------------------------------------------- the index of the audit


def entries(folder: Path) -> tuple[list[dict], list[str]]:
    """The entries of the audit, by date then file, and the problems of those that break its convention."""
    found, problems = [], []
    for path in sorted(folder.glob("*.md")):
        if path.name == README:
            continue
        match = ENTRY.match(path.name)
        first = path.read_text().split("\n", 1)[0]
        heading = HEADING.match(first)
        if not match:
            problems.append(f"{path.name}: the name of an entry is <YYYY-MM-DD>-<subject>.md (lower case)")
            continue
        if not heading:
            problems.append(f"{path.name}: its first line is its heading, '## <title> (<task>) - <D Month YYYY>'")
            continue
        try:
            date = datetime.strptime(match.group(1), "%Y-%m-%d").date()
            said = heading["date"] and datetime.strptime(heading["date"], "%d %B %Y").date()
        except ValueError as error:
            problems.append(f"{path.name}: {error}")
            continue
        if said and said != date:
            problems.append(f"{path.name}: its heading says {heading['date']}, its name {date.isoformat()}")
            continue
        found.append({"date": date.isoformat(), "task": heading["task"] or "", "title": heading["title"],
                      "file": path.name})
    return sorted(found, key=lambda e: (e["date"], e["file"])), problems


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def index(project: Path) -> tuple[str, list[str]]:
    """The text between the markers (without them), and the problems of the entries."""
    result = audit(project)
    listed, problems = entries(project / AUDIT)
    lines = [
        "",
        "",
        f"**The audit of this tree** (`tools/audit_api.py`): {_count(result['modules_reviewed'], 'module')} in "
        f"`dyna_jax/`, {_count(result['public_definitions_reviewed'], 'public definition')}, "
        f"{_count(len(result['public_names']), 'public name')},",
        f"{_count(len(result['delegations_to_review']), 'delegation')} to read, "
        f"{_count(len(result['identical_bodies']), 'identical body', 'identical bodies')}, "
        f"{_count(len(result['public_aliases']), 'public alias', 'public aliases')}.",
        "",
        f"{_count(len(listed), 'entry', 'entries')}, by date:",
        "",
        "| Date | Task | Entry | File |",
        "|---|---|---|---|",
    ]
    lines += [f"| {e['date']} | {_cell(e['task']) or '—'} | {_cell(e['title'])} | [`{e['file']}`]({e['file']}) |"
              for e in listed]
    return "\n".join(lines + [""]), problems


def _split(text: str, where: Path) -> tuple[str, str, str]:
    """The text before the index (with its first marker), the index, and the text after (with its last marker)."""
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        raise ValueError(f"{where}: the index of the audit lies between the lines\n{BEGIN}\n{END}\n"
                         "once each, in this order: put them back")
    head, rest = text.split(BEGIN)
    body, tail = rest.split(END)
    return head + BEGIN, body, END + tail


def write_index(project: Path) -> list[str]:
    path = project / AUDIT / README
    head, _, tail = _split(path.read_text(), path)
    body, problems = index(project)
    path.write_text(head + body + tail)
    return problems


def check_index(project: Path) -> list[str]:
    """The reasons why the index of the audit is stale or wrong, none when it is up to date."""
    path = project / AUDIT / README
    try:
        _, written, _ = _split(path.read_text(), path)
    except (OSError, ValueError) as error:
        return [str(error)]
    expected, problems = index(project)
    if written != expected:
        old, new = set(written.split("\n")), set(expected.split("\n"))
        lost = [line for line in written.split("\n") if line not in new]
        gained = [line for line in expected.split("\n") if line not in old]
        said = "; ".join([f"to remove: {line[:100]}" for line in lost[:3]] +
                         [f"to add: {line[:100]}" for line in gained[:3]]) or "the order of its lines"
        problems.append(f"{AUDIT / README}: the index or the counts of the audit are stale ({said}): run "
                        "tools/audit_api.py --index and commit it")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--strict", action="store_true", help="fail on identical bodies or public aliases")
    parser.add_argument("--index", action="store_true", help=f"write the index of {AUDIT / README}")
    parser.add_argument("--check-index", action="store_true", help=f"fail when the index of {AUDIT / README} is stale")
    args = parser.parse_args()
    project = args.project.resolve()
    status = 0
    if args.index or args.check_index:
        problems = write_index(project) if args.index else check_index(project)
        for problem in problems:
            print(problem)
        status = int(bool(problems))
        if args.index and not problems:
            print(f"{AUDIT / README}: index written")
    result = audit(project)
    if not (args.index or args.check_index):
        print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.strict and (result["identical_bodies"] or result["public_aliases"]):
        status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
