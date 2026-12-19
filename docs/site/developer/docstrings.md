# Docstrings

The {doc}`/api/index` is generated from the docstrings of the public names (the `__all__` of the ten packages). Two
generators read them: this site (Sphinx autodoc and autosummary, `docs/site/_ext/dyna_jax_docs.py`) and
`tools/api_reference.py`, a Markdown reference with no dependency, to read in a terminal or an editor; both use
the same rules to find the public names and the `#:` comments of the constants.

## What a docstring must say

`tests/test_reference_docs.py` enforces: every public function, method and property has a docstring; every parameter
of a public function or method is named in it; every public field of a public record (a NamedTuple or a dataclass) is
named in the class docstring; every public constant has a `#:` comment above its assignment; every backquoted
reference that starts with `dj.` or a package name resolves to a documented name.

Beyond the test, a docstring of a public entry says, when it applies: the shapes and dtypes of the arrays
(`[n_nodes, 3]`), the units (DynaJAX has none of its own: the user's consistent system), what is a differentiable
value and what is static, its behaviour under `jax.jit`, `jax.vmap` and `jax.grad` and the limits of its derivatives,
its errors, and the device where each part runs.

## The format

The target format is NumPy's, with its sections:

```text
"""One line that says what it computes.

A paragraph that says when to use it.

Parameters
----------
structure : model.Structure
    The model, from ``Setup.build``.
values : dict, optional
    Named values ``{"<declaration>.<keyword>": value}``; differentiable.

Returns
-------
StaticResult
    ``displacement`` [n_nodes, dim], ``reactions`` [n_nodes, dim], ...

Raises
------
ValueError
    An unknown key, with the close names.

Notes
-----
Differentiation: the implicit function theorem on the equilibrium.

See Also
--------
modal_analysis, transient_analysis

Examples
--------
>>> result = dj.analysis.static_analysis(structure)
"""
```

Most docstrings of the library were written before the site, as prose with bullet lists; some already use NumPy
sections (`elements.reference_element`). Both render in the reference: the extension of the site escapes the
characters that reStructuredText would read as markup (a `|x|` norm, a `*args`), and counts the remaining markup
warnings of the docstrings instead of failing the build on them (`DYNA_JAX_DOCS_DOCSTRINGS=show tools/docs.sh` lists
them). The migration to the NumPy sections goes package by package, each in its own change, so as not to collide with
the work in progress on the same modules: its text only, never a name, a signature or a behaviour.

## Conventions inside the text

* ``` ``code`` ``` (double backquotes) for literal code and values.
* `` `name` `` (single backquotes) for a public name: `Setup.build`, `model.Setup`, `dj.analysis.modal_analysis`; the
  site turns it into a link when it resolves, and code otherwise.
* Lines of at most 120 columns; English; no `print` in the library (messages go to `logging`).
