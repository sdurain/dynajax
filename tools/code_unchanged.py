"""Check that a branch changed only the text of the code: docstrings and type annotations (task MD6).

    ~/venv-dyna-jax/bin/python tools/code_unchanged.py [BASE]      # BASE: a git ref, default the merge base with main

For each ``.py`` file of ``dyna_jax/`` that differs from BASE, the syntax tree of the file at HEAD and
the one at BASE are compared after removing from both the docstrings, the annotations (of the arguments, the returns and
the annotated assignments) and the imports that only serve them (``__future__``, ``typing``, ``collections.abc`` and the
``if TYPE_CHECKING:`` blocks). A file whose trees differ is listed with the first node that differs; the exit code is 1.
Comments and layout are not in the tree, so they may change freely.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPING_MODULES = ("typing", "collections.abc", "typing_extensions")
#: Modules a type annotation may name at run time (so that ``typing.get_type_hints`` resolves it); the module already
#: loads them, so their import changes nothing. ``from __future__ import annotations`` is not here: adding it would
#: change what a field annotation evaluates to, so it is reported.
ANNOTATION_MODULES = ("os", "jax", "numpy")
#: A name of an import that a module already makes, added to it only to annotate (the same module, no cycle).
ANNOTATION_NAMES = ("ReducedModel",)
SCOPES = ("dyna_jax",)


class _Strip(ast.NodeTransformer):
    """Remove docstrings, annotations and the imports that only serve them."""

    def _body(self, node):
        body = [self.visit(child) for child in node.body]
        body = [child for child in body if child is not None]
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        node.body = body or [ast.Pass()]
        return node

    def visit_Module(self, node):
        return self._body(node)

    def visit_ClassDef(self, node):
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        self._classes.append(node)
        try:
            return self._body(node)
        finally:
            self._classes.pop()

    def visit_FunctionDef(self, node):
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.returns = None
        args = node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, *filter(None, (args.vararg, args.kwarg))):
            arg.annotation = None
        return self._body(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    _classes: list = []

    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.copy_location(ast.Expr(value=node.target), node)
        if self._classes and node in self._classes[-1].body:
            # ``x = v`` -> ``x: T = v`` in a class body makes a field of a dataclass or an equinox module: kept
            return ast.copy_location(ast.AnnAssign(target=node.target, annotation=ast.Constant(None),
                                                   value=self.visit(node.value), simple=node.simple), node)
        return ast.copy_location(ast.Assign(targets=[node.target], value=self.visit(node.value)), node)

    def visit_ImportFrom(self, node):
        if node.module in TYPING_MODULES:
            return None
        node.names = [a for a in node.names if a.name not in ANNOTATION_NAMES] or node.names
        return node

    def visit_Import(self, node):
        kept = [a for a in node.names if a.name not in TYPING_MODULES + ANNOTATION_MODULES]
        return ast.copy_location(ast.Import(names=kept), node) if kept else None

    def visit_If(self, node):
        test = node.test
        if (isinstance(test, ast.Name) and test.id in ("TYPE_CHECKING", "_TYPE_CHECKING")) or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"):
            return None
        return self.generic_visit(node)


def normalized(source: str) -> list[str]:
    """The dump of each top-level statement of ``source``, docstrings and annotations removed."""
    tree = _Strip().visit(ast.parse(source))
    return [ast.dump(node) for node in tree.body]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def differing(base: str | None = None) -> list[str]:
    """The files whose code differs from ``base`` beyond docstrings and annotations (empty: the code is unchanged)."""
    base = base or _git("merge-base", "HEAD", "main").strip()
    names = _git("diff", "--name-only", "--diff-filter=ACMRD", base, "HEAD", "--", *SCOPES).split()
    bad = []
    for name in names:
        if not name.endswith(".py"):
            continue
        try:
            old = _git("show", f"{base}:{name}")
        except subprocess.CalledProcessError:
            continue                                    # a new file: nothing to compare
        try:
            new = _git("show", f"HEAD:{name}")
        except subprocess.CalledProcessError:
            bad.append(f"{name}: deleted or renamed")
            continue
        a, b = normalized(old), normalized(new)
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            bad.append(f"{name}: statement {first} differs ({len(a)} before, {len(b)} after)")
    return bad


def main(argv: list[str]) -> int:
    bad = differing(argv[0] if argv else None)
    for line in bad:
        sys.stdout.write(line + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
