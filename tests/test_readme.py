"""The README of the public repository: its python blocks run, in order, in one namespace, from the root of the
checkout, and their ``assert`` lines hold; the landing page of the site shows the same example, without them.

The public README is ``tools/release/README.md`` here and ``README.md`` in the repository that
``tools/release/export.py`` writes (it has no ``tools/release/``). Measured on the CPU (18 December 2026): the
derivative of the deflection with respect to E against ``-deflection / E``, relative error 1.5e-12, tolerance 1e-6;
about 10 s.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = next(p for p in (ROOT / "tools" / "release" / "README.md", ROOT / "README.md") if p.is_file())


def test_the_python_blocks_of_the_public_readme_run():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)
    assert blocks, README
    code = "\n".join(blocks)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]


def test_the_landing_page_of_the_site_shows_the_example_of_the_readme():
    landing = (ROOT / "docs" / "site" / "index.md").read_text(encoding="utf-8")
    shown = re.search(r"```\{code-block\} python\n(?::\w+:[^\n]*\n)*\n(.*?)```", landing, flags=re.S)
    assert shown, "docs/site/index.md has no {code-block} python"
    block = re.search(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S).group(1)
    readme = "".join(line for line in block.splitlines(keepends=True) if not line.startswith("assert "))
    assert shown.group(1) == readme
