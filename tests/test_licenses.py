"""``tools/licenses.py``, the licence gate of the distributions added to the venv: it fails on a declared GPL, LGPL
or AGPL and only lists the other licence texts that mention them (decision 2026-11-20-viewer-pyvista.md).

Fake distributions (a ``.dist-info`` folder each) are put on the subprocess's ``PYTHONPATH``.
"""
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "licenses.py"


def _fake(site: Path, name: str, version: str, fields: str, files: dict | None = None):
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    names = "".join(f"License-File: {file}\n" for file in files or {})
    head = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n" if fields else ""      # no fields: broken
    (info / "METADATA").write_text(f"{head}{fields}{names}")
    for file, text in (files or {}).items():                         # latin-1: not always UTF-8
        (info / "licenses").mkdir(exist_ok=True)
        (info / "licenses" / file).write_bytes(text.encode("latin-1"))
    (info / "RECORD").write_text("".join(f"{info.name}/licenses/{file},,\n" for file in files or {}))


def _run(site: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(site)}, timeout=120)


def test_a_declared_gpl_family_fails_and_a_mention_does_not(tmp_path):
    site = tmp_path / "site"
    _fake(site, "fake-gpl", "1.0", "Classifier: License :: OSI Approved :: GNU General Public License v3 (GPLv3)\n")
    _fake(site, "fake-lgpl", "2.0", "License-Expression: LGPL-2.1-or-later\n")
    _fake(site, "fake-agpl", "3.0", "License: GNU Affero General Public License v3\n")
    _fake(site, "fake-library", "4.0", "License: GNU Library or Lesser General Public License\n")
    _fake(site, "fake-dual", "5.0", "License-Expression: MIT OR GPL-2.0-or-later\n")
    _fake(site, "fake-psf", "6.0", "License-Expression: PSF-2.0\n",
          {"LICENSE": "most Python releases have also been GPL-compatible"})
    _fake(site, "fake-latin1", "7.0", "License: BSD | see COPYING\n",
          {"COPYING": "Copyright \xa9 the authors; bundles a part under the GNU General Public License"})
    _fake(site, "fake-broken", "8.0", "")
    done = _run(site, "fake-gpl", "fake-lgpl", "fake-agpl", "fake-library", "fake-dual")
    assert done.returncode == 1
    assert "declared by: fake-gpl, fake-lgpl, fake-agpl, fake-library, fake-dual" in done.stderr
    done = _run(site, "fake-psf", "fake-latin1")
    assert done.returncode == 0, done.stderr
    assert "| fake-psf | 6.0 | PSF-2.0 | no | LICENSE |" in done.stdout
    assert "| fake-latin1 | 7.0 | BSD \\| see COPYING | no | COPYING |" in done.stdout


def test_since_a_freeze_checks_only_what_was_added_or_upgraded(tmp_path):
    """The freeze of the environment as it is, plus a fake distribution at another version: --since checks the
    upgraded one and the added one, not those the freeze lists at their version (nor pip, left out of a
    freeze without --all)."""
    site = tmp_path / "site"
    _fake(site, "fake-upgraded", "2.0", "License-Expression: MIT\n")
    _fake(site, "fake-added", "1.0", "License-Expression: GPL-3.0-only\n")
    _fake(site, "fake-kept", "1.0", "License-Expression: MIT\n")
    present = sorted({dist.metadata.get("Name"): dist.version for dist in metadata.distributions()
                      if dist.metadata.get("Name")}.items())
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("".join(f"{name}=={version}\n" for name, version in present if name != "pip")
                      + "fake-upgraded==1.0\nfake-kept==1.0\n")
    done = _run(site, "--since", freeze)
    assert done.returncode == 1
    rows = [line.split(" | ")[0] for line in done.stdout.splitlines() if line.startswith("| fake")]
    assert rows == ["| fake-added", "| fake-upgraded"]
    assert "pip" not in done.stdout
