"""The rules of the example notebooks, defined once: ``tests/test_examples.py`` checks every notebook with them, and
the hook of the agents at each edit (``tools/hooks.py``, in the development repository).

A notebook of ``examples/<folder>/`` (`EXAMPLE_FOLDERS`) is saved without outputs, and its lines of code are at most
`EXAMPLE_WIDTH` characters: they read in a narrow window and paste without wrapping.
"""
from __future__ import annotations

import json
from pathlib import Path

#: The longest line of code of an example (a notebook or a script of ``examples/<folder>/``).
EXAMPLE_WIDTH = 88
#: The folders of the example notebooks under ``examples/``.
EXAMPLE_FOLDERS = ("basic_examples", "usecase")


def code_lines(path: Path) -> list[tuple[str, str]]:
    """``(where, line)`` of every line of code of an example: a notebook (its code cells) or a Python file."""
    if path.suffix == ".py":
        return [(f"{path.name}:{k}", line) for k, line in enumerate(path.read_text().splitlines(), start=1)]
    cells = json.loads(path.read_text())["cells"]
    return [(f"{path.name}, cell {c}, line {k}", line)
            for c, cell in enumerate(cells) if cell["cell_type"] == "code"
            for k, line in enumerate("".join(cell["source"]).splitlines(), start=1)]


def saved_outputs(path: Path) -> list[int]:
    """The code cells of a notebook (numbered among the code cells) saved with outputs or an execution count."""
    cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    return [k for k, c in enumerate(cells) if c.get("outputs") or c.get("execution_count") is not None]
