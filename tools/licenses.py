"""The licences of Python distributions, read by importlib.metadata; fails on the GPL family.

Run it with the interpreter of the environment to check (the shared venv by default):

    pip freeze > before.txt
    pip install <packages>
    ~/venv-dyna-jax/bin/python tools/licenses.py --since before.txt
    ~/venv-dyna-jax/bin/python tools/licenses.py trame-pyvista ipywidgets

``--since FREEZE`` checks every distribution installed now that the freeze does not list with the same
version (added or upgraded), but pip, setuptools, wheel and distribute when the freeze does not list them
(``pip freeze`` leaves them out without ``--all``); names check those distributions.

For each one it reads the declared licence: ``License-Expression`` (PEP 639), else the ``License ::`` classifiers,
else the ``License`` field. The verdict searches the GPL family (GPL, LGPL, AGPL, "GNU ... General Public License")
in that declaration: the script exits with 1 if any distribution declares it, 0 otherwise (2 on a usage error). A
dual licence that offers a permissive option (``MIT OR GPL-2.0``) fails too, on purpose: a person reads it and
decides. It also lists the other licence texts that mention the GPL family, without failing on them: the licence
files the distribution ships (``License-File``), and the ``License`` field when an expression or a classifier is
the declaration (it then often holds every licence text of the wheel). A bundled component's licence shows there
(scipy's libgfortran, GPL-3.0 with the GCC exception; matplotlib's FreeType, FTL or GPL), but so does the history
of the PSF licence ("GPL-compatible", in aiohappyeyeballs and pip's distlib): a person reads them. It prints a
Markdown table.

Decision docs/decisions/2026-11-20-viewer-pyvista.md (step 0 of the viewer plan).
"""
from __future__ import annotations

import argparse
import re
import sys
from importlib import metadata
from pathlib import Path

#: Left out of ``pip freeze`` unless ``--all``.
FREEZE_LEAVES_OUT = {"pip", "setuptools", "wheel", "distribute"}
#: GPL, LGPL, AGPL (GPLv3, LGPL-2.1-or-later...) and their names, "GNU [Affero | Lesser | Library or Lesser]
#: General Public License": no other licence's name holds "General Public License".
GPL = re.compile(r"(?<![A-Za-z])[AL]?GPL|General\s+Public\s+Licen[cs]e", re.I)


def normalized(name: str) -> str:
    """PEP 503 name: lower case, runs of -, _ and . as one -."""
    return re.sub(r"[-_.]+", "-", name).lower()


def frozen(path: Path) -> dict[str, str]:
    """{normalized name: version or ""} of a ``pip freeze`` file (pinned, direct references, editables)."""
    found = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        editable = re.match(r"#.*\((\S+?)==(\S+)\)\s*$", line)     # "# Editable ... install (name==1.0)"
        if editable:
            found[normalized(editable[1])] = editable[2]
        elif line and not line.startswith(("#", "-")):
            name, separator, version = (re.split(r"\s*(==|@)\s*", line, maxsplit=1) + ["", ""])[:3]
            found[normalized(name)] = version if separator == "==" else ""
    return found


def installed() -> dict[str, metadata.Distribution]:
    """{normalized name: distribution} of the running interpreter."""
    return {normalized(dist.metadata["Name"]): dist for dist in metadata.distributions()
            if dist.metadata.get("Name")}                              # a broken .dist-info has no name


def declaration(dist: metadata.Distribution) -> tuple[str, str]:
    """(where, text) of the licence the distribution declares: its ``License-Expression``, else its ``License ::``
    classifiers (one per line), else its ``License`` field; ("", "") if none."""
    meta = dist.metadata
    expression = (meta.get("License-Expression") or "").strip()
    if expression:
        return "License-Expression", expression
    classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    if classifiers:
        return "Classifier", "\n".join(classifiers)
    text = (meta.get("License") or "").strip()
    return ("License", text) if text else ("", "")


def declared(dist: metadata.Distribution) -> str:
    """The declared licence on one line, for the table."""
    where, text = declaration(dist)
    if where == "Classifier":
        return ", ".join(line.split("::")[-1].strip() for line in text.splitlines())
    return text.splitlines()[0][:80] if text else "not declared"


def declares_gpl(dist: metadata.Distribution) -> bool:
    """Whether the declared licence is of the GPL family."""
    return bool(GPL.search(declaration(dist)[1]))


def licence_text(dist: metadata.Distribution, name: str) -> str:
    """A licence file of the distribution (in ``licenses/`` since PEP 639, at the top before), "" if absent; a
    file that is not UTF-8 is decoded with replacements."""
    for candidate in (f"licenses/{name}", name):
        try:
            text = dist.read_text(candidate)
        except UnicodeDecodeError:
            text = next((path.read_binary().decode("utf-8", "replace") for path in dist.files or []
                         if path.as_posix().endswith(f".dist-info/{candidate}")), "")
        if text:
            return text
    return ""


def texts_mentioning_gpl(dist: metadata.Distribution) -> list[str]:
    """The licence texts besides the declaration that mention the GPL family: the ``License`` field when it is
    not the declaration, then the licence files."""
    found = []
    if declaration(dist)[0] != "License" and GPL.search(dist.metadata.get("License") or ""):
        found.append("License field")
    return found + [name for name in dist.metadata.get_all("License-File") or []
                    if GPL.search(licence_text(dist, name))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="distributions to check")
    parser.add_argument("--since", type=Path, help="a pip freeze file: check what was added or upgraded since")
    args = parser.parse_args(argv)
    if bool(args.names) == bool(args.since):
        parser.error("give either distribution names or --since FREEZE")
    present = installed()
    if args.since:
        before = frozen(args.since)
        chosen = sorted(name for name, dist in present.items()        # "" : a direct reference, kept as it was
                        if (name not in before and name not in FREEZE_LEAVES_OUT)
                        or before.get(name, "") not in ("", dist.version))
    else:
        missing = [name for name in args.names if normalized(name) not in present]
        if missing:
            parser.error(f"not installed: {', '.join(missing)}")
        chosen = [normalized(name) for name in args.names]
    rows, failed = [], []
    for name in chosen:
        dist = present[name]
        if declares_gpl(dist):
            failed.append(dist.metadata["Name"])
        verdict = "**yes**" if declares_gpl(dist) else "no"
        files = ", ".join(texts_mentioning_gpl(dist)) or "-"
        cells = [dist.metadata["Name"], dist.version, declared(dist), verdict, files]
        rows.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    print("| Distribution | Version | Declared licence | GPL, LGPL or AGPL declared "
          "| Other licence texts mentioning it |")
    print("|---|---|---|---|---|")
    print("\n".join(rows))
    if failed:
        print(f"\nGPL family declared by: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\n{len(rows)} distributions, none declares the GPL family")
    return 0


if __name__ == "__main__":
    sys.exit(main())
