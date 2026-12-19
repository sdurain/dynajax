"""The options of the viewer as keyword arguments of ``show``, ``shot``, ``film`` and ``figure`` (task E14): what an
editor shows under the cursor, its signature and its docstring. Without rendering: the four signatures against
`OPTIONS` (no ``**options`` left), the same default and annotation of each option in the four, a docstring that
describes every argument and each option in the same words, the defaults of the signatures those of `_look`, and a
misspelt option refused by Python itself.
"""
import inspect
import re

import pytest

import dyna_jax as dj
from dyna_jax.view._look import OPTIONS, _look
from test_render import beam_modes, planar_model, planar_result

PUBLIC = (dj.view.show, dj.view.shot, dj.view.film, dj.view.figure)


def described(function) -> dict:
    """{argument: the lines of its entry} of the section ``Parameters`` of a numpydoc docstring."""
    block = inspect.getdoc(function).split("Parameters\n----------\n", 1)[1]
    entries, name = {}, None
    for line in block.splitlines():
        match = re.match(r"(\w+) : ", line)
        if match:
            name = match.group(1)
            entries[name] = [line]
        elif name is not None and line.startswith("    "):
            entries[name].append(line)
        else:
            name = None
    return entries


def test_every_option_is_a_keyword_argument_described_alike_in_the_four_functions():
    """Each option of `OPTIONS` is a keyword-only argument of show, shot, film and figure, at the end of each
    signature in the order of `OPTIONS`, of the same default and annotation in the four; no ``**options``. Each
    docstring describes every argument of its function, and each option in the same words as ``show``. Exact
    comparisons of texts and values (no tolerance)."""
    reference = inspect.signature(dj.view.show).parameters
    words = described(dj.view.show)
    for function in PUBLIC:
        parameters = inspect.signature(function).parameters
        assert not [p for p in parameters.values() if p.kind is p.VAR_KEYWORD], function.__name__
        assert list(parameters)[-len(OPTIONS):] == list(OPTIONS), function.__name__
        for name in OPTIONS:
            p = parameters[name]
            assert p.kind is p.KEYWORD_ONLY, (function.__name__, name)
            assert (p.default, p.annotation) == (reference[name].default, reference[name].annotation), name
        entries = described(function)
        assert set(entries) == set(parameters), (function.__name__, sorted(set(parameters) ^ set(entries)))
        for name in OPTIONS:
            assert entries[name] == words[name], (function.__name__, name)
            assert len(entries[name]) <= 4, (function.__name__, name)               # concise: at most 3 lines


def test_the_defaults_of_the_signatures_are_those_of_look_and_a_misspelt_option_is_refused(tmp_path):
    """An option left out of ``_look`` takes the default of the signatures: the same ``_Look`` for a model, a result
    and modes (exact equality of the dataclasses). ``field="auto"`` is the field chosen by default; a misspelt
    option is the TypeError of Python (an editor flags it before), ``triad`` a bool."""
    defaults = {name: inspect.signature(dj.view.show).parameters[name].default for name in OPTIONS}
    for scene in (planar_model(), planar_result(), beam_modes()):
        assert _look(scene, dict(defaults)) == _look(scene, {})
    assert _look(planar_result(), {"field": "auto"}).field == "displacement"
    assert _look(planar_model(), {"field": "auto"}).field == "part"
    with pytest.raises(TypeError, match="unexpected keyword argument 'fild'"):
        dj.view.show(planar_model(), fild="part")
    with pytest.raises(TypeError, match="unexpected keyword argument 'colour'"):
        dj.view.shot(planar_model(), tmp_path / "x.png", colour="red")
    with pytest.raises(TypeError, match="triad is True"):
        _look(planar_model(), {"triad": "yes"})
    assert _look(planar_model(), {}).triad is True and _look(planar_model(), {"triad": False}).triad is False
