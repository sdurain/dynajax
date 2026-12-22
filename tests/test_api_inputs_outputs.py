"""Every public function and class says its inputs and its outputs, where the user reads them: in its docstring, which
the cursor, ``help()`` and the API page of the site show (decision ``docs/decisions/2026-12-19-reference-pages.md``).

* A function or method: each argument in ``Parameters`` with its type and a text (their names and order:
  ``tests/test_hover_docstrings.py``), and a ``Returns`` section with a type and a text when it returns something. A
  property has neither: its summary says what it is. The pytree protocol of JAX is exempt.
* A class: each argument of its constructor, and each field of a record, in ``Parameters`` or ``Attributes``, with its
  type and a text.

Oracle: ``inspect`` on the real ``dj.<package>.__all__`` and the public modules it names.
"""
import importlib.util
import inspect
import re
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
#: The pytree protocol: JAX calls it, the user does not.
PYTREE = {"tree_flatten", "tree_unflatten"}
#: The classes whose constructor the library alone calls: their docstring names what builds them, and their attributes.
BUILT = {"model.Structure": "Setup.build", "reduction.ReducedModel": "reduce"}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_reference = _load("test_reference_docs")


def sections(doc):
    """``{section: {name: (type, text)}}`` of a numpydoc docstring; the entries ``a, b : type`` give ``a`` and ``b``.
    ``Returns`` has one key per type."""
    lines, found, current = (doc or "").split("\n"), {}, None
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and line.strip() and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            current = found.setdefault(line.strip(), {})
            names = ()
        elif current is None or re.fullmatch(r"-{3,}", line.strip()):
            continue
        elif line.strip() and not line.startswith(" "):
            name, _, kind = line.partition(" : ")
            names = [n.strip().lstrip("*") for n in name.split(",")] if kind else [line.strip()]
            for n in names:
                current[n] = (kind.strip(), "")
        elif line.strip():
            for n in names:
                current[n] = (current[n][0], (current[n][1] + " " + line.strip()).strip())
    return found


def public_functions():
    """(label, function) of every public function and method, those of the public modules included, properties out."""
    for package, name, obj in _reference._public_objects():
        base = f"{package}.{name}"
        if inspect.isfunction(obj):
            yield base, obj
        elif inspect.isclass(obj):
            yield from _methods(base, obj)
        elif isinstance(obj, types.ModuleType):
            for member in _reference._generator()._public_names(obj):
                value = getattr(obj, member)
                if inspect.isfunction(value):
                    yield f"{base}.{member}", value
                elif inspect.isclass(value):
                    yield from _methods(f"{base}.{member}", value)


def _methods(base, cls):
    for member, value in _reference._public_members(cls):
        if not isinstance(value, property) and member not in PYTREE:
            yield f"{base}.{member}", inspect.unwrap(getattr(value, "__func__", value))


def public_classes():
    """(label, class) of every public class, those of the public modules included, but the exceptions."""
    for package, name, obj in _reference._public_objects():
        if inspect.isclass(obj) and not issubclass(obj, BaseException):
            yield f"{package}.{name}", obj
        elif isinstance(obj, types.ModuleType):
            for member in _reference._generator()._public_names(obj):
                if inspect.isclass(getattr(obj, member)):
                    yield f"{package}.{name}.{member}", getattr(obj, member)


def test_every_public_function_describes_its_inputs_and_its_outputs():
    missing = []
    for label, func in public_functions():
        signature, found = inspect.signature(func), sections(inspect.getdoc(func))
        for name in signature.parameters:
            if name not in ("self", "cls") and not all(found.get("Parameters", {}).get(name, ("", ""))):
                missing.append(f"{label}({name})")
        returned = signature.return_annotation
        if returned not in (None, "None") and not all(
                text for _, text in found.get("Returns", {"": ("", "")}).values()):
            missing.append(f"{label} -> {returned}")
    assert missing == [], f"{len(missing)} inputs or outputs not described"


def test_every_public_class_describes_its_inputs_and_its_fields():
    missing = []
    for label, cls in public_classes():
        found = sections(inspect.getdoc(cls))
        described = {**found.get("Parameters", {}), **found.get("Attributes", {})}
        init = cls.__init__ if "__init__" in vars(cls) or _reference._is_record(cls) else None
        names = set(getattr(cls, "_fields", ()))
        if label in BUILT:
            assert f"Built by `{BUILT[label]}`." in inspect.getdoc(cls)
            assert found["Attributes"], label
        elif init is not None and not names:
            names = set(inspect.signature(cls).parameters)
        for name in sorted(names):
            if not name.startswith("_") and name != "kwargs" and not all(described.get(name, ("", ""))):
                missing.append(f"{label}.{name}")
    assert missing == [], f"{len(missing)} inputs or fields not described"
