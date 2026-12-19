"""What a docstring or a guide says to a public reader: the tasks of the development plans, the plans and the
decisions (``docs/plans/``, ``docs/decisions/``, kept in the development repository) that the text cites, left out.

Read by the extension of the site (`dyna_jax_docs`) for the docstrings, and by the export of the public repository for
the Markdown. Regular expressions only.
"""
from __future__ import annotations

import re

#: A task of the development plans, as the docstrings cite it (``task T02.11``, ``task E8``, ``tasks T12.2 to
#: T12.4``).
_ID = r"[A-Z]{1,3}\d+(?:\.\d+)?"
_TASK = rf"[Tt]asks? {_ID}(?:\s*(?:to|and|,)\s*{_ID})*"
#: A note of the development (its folder and ``.md`` optional; a line may break after a hyphen; a section of it in
#: quotes), and a citation of one or of several.
_PATH = r"(?:docs/(?:decisions|plans)/)?20\d\d-\d\d-\d\d-(?:[\w-]|(?<=-)\s+)+(?:\.md)?"
_NAME = rf"(?:``{_PATH}``|`{_PATH}`|{_PATH}(?![\w`]|\.md))"
_SECTION = r"(?:,\s*(?:section\s+)?\"[^\"]+\")?"
_NOTE = rf"(?:{_NAME}|D-?\d+(?:\s+\(``?docs/[^)]*\)|\s+\(docs/[^)]*\))?|of \d\d/\d\d){_SECTION}"
_STEPS = r"(?:steps?\s+\w+(?:\s+and\s+\w+)?\s+of\s+)?"
_DECISION = (rf"(?:(?:the\s+)?(?:hytwin\s+)?[Dd]ecisions?|{_STEPS}the\s+plan)\s+{_NOTE}"
             rf"(?:(?:,\s*and|,|;|\s+and)\s+{_NOTE})*")


def _rewrites(cited: str) -> list:
    """Where the texts say where ``cited`` went: rewritten in this order, on the whole text."""
    return [
        (re.compile(rf"\s*\(\s*{cited}\s*\)"), ""),                        # "... (task T02.3)."
        (re.compile(rf"\(\s*{cited}\s*[,:;]\s*"), "("),                    # "(task T02.1, decision ...)"
        (re.compile(rf"\s*:\s*{cited}(?=\s*\))"), ""),                     # "(`motion`: task TR4)"
        (re.compile(rf"\s*[,;]\s*{cited}(?=\s*[).:;,])"), ""),             # "..., task T02.4): ..."
    ]


_TASKS = [
    *_rewrites(_TASK),
    (re.compile(rf"\s+(?:of|by|from|since|before)\s+(?:the\s+)?{_TASK}"), ""),   # "measured by task E0"
    (re.compile(rf"[ \t]*\b(?:the\s+)?{_TASK}\s*,[ \t]*"), " "),           # ": task TR2, decision"
    (re.compile(rf"[ \t]*\b(?:the\s+)?{_TASK}"), ""),                      # what is left; the whitespace after it kept
]
_DECISIONS = [
    (re.compile(r"\s*\(D-?\d+(?:\s+points?\s+\d+(?:\s+and\s+\d+)?)?\)"), ""),                  # "(D-018 point 1)"
    (re.compile(r",\s*D-?\d+(?=\s*\))"), ""),                            # "(schema 3, D-018)"
    (re.compile(rf"\s*:\s*{_DECISION}\s*;"), ";"),                       # "(`modes=n`: decision ...; `_basis`)"
    *_rewrites(_DECISION),
    (re.compile(rf"(?:(?<=\.)|^)[ \t]*{_DECISION}\s*(?:\.|;[^.;]*\.)(?=\s|$)", re.MULTILINE), ""),   # its own sentence
]


def _keeping_the_lines(pattern, replacement: str, text: str) -> str:
    """``pattern`` replaced in ``text``; where the match held a line break, the line breaks after the punctuation that
    follows, at the indentation it had."""
    out, at = [], 0
    while match := pattern.search(text, at):
        out += [text[at:match.start()], replacement]
        at = match.end()
        breaks = re.findall(r"\n[ \t]*", match.group(0))
        if breaks and not replacement:
            after = re.match(r"[).:;,]*(?=[ \t]+\S)", text[at:])
            if after:
                out += [after.group(0), breaks[-1]]
                at += after.end()
                at += len(text[at:]) - len(text[at:].lstrip(" \t"))
    return "".join(out) + text[at:]


def without_notes(text: str) -> str:
    """``text`` without its citations of the tasks and of the decisions of the development."""
    for pattern, replacement in _TASKS:
        text = pattern.sub(replacement, text)
    for pattern, replacement in _DECISIONS:
        text = _keeping_the_lines(pattern, replacement, text)
    return text
