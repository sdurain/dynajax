# Writing the documentation

This page is the contract of the documentation site: where each kind of page lives, how it is written, and how it is
checked. It is also the brief of anyone who adds a page.

## The rules that never bend

1. **Document what exists.** Every name, keyword and behaviour described here is in the code of the tree being
   documented. A feature that is planned is not described, not even as "coming soon"; a limit is described as a limit.
2. **Every figure is measured.** A number written in the prose (an error against a closed form, a computing time, a
   speed-up) comes from a script of the site that prints it at each build, or from a test or a benchmark of the
   repository that is named next to it, with its date and machine. A benchmark that was not run is not a result.
3. **Every example runs.** The scripts of `docs/site/sources/` are executed at each build of the site and by
   `tests/test_docs_site.py` in `tools/check.sh`; the Python blocks of the Markdown pages are executed by the same
   test. A snippet that cannot run alone does not belong on a page: write it completely, or make it a script.
4. **The public API is not changed for the documentation.** If a page needs a name that is private, the page shows
   the public way, or says that there is none.
5. **References are verified.** A reference enters `docs/site/references.bib` only when its authors, title, venue and
   year are certain; a DOI is written only when it is known exactly.

## Where the pages live

| What | Source | Format | Built into |
|---|---|---|---|
| Landing page, prose sections | `docs/site/<section>/*.md` | MyST Markdown | the same path |
| First steps, learning path, checks of the verification | `docs/site/sources/{first_steps,learn,checks}/` | Sphinx-Gallery scripts | `getting_started/first_steps/`, `learn/`, `verification/checks/` (generated, ignored by git) |
| Examples | the notebooks of `examples/` | Jupyter | `examples/<notebook>.md` and `examples/images/` (written by `tools/site/examples.py`, committed) |
| API reference | the docstrings of `dyna_jax/`, `docs/site/api/index.rst` | reST (autodoc) | `api/<package>.rst` and `api/generated/` (generated at each build by `_ext/dyna_jax_docs.py`) |
| Bibliography | `docs/site/references.bib` | BibTeX | cited with `` {cite:p}`key` `` |

The sections of the site follow Diátaxis and are fixed: Get started, Tutorials (DynaJAX 101), How-to guides (one
task a page, `howto/`), Examples, Reference (API, user guide, glossary), Background (why, theory, verification),
Developer guide. A new page goes into the `toctree` of its folder's `index.md` (a section groups folders by its own
index page). No page names a task, a plan or a person of the development (`tests/test_site_wording.py`).

## A script of `docs/site/sources/`

A script is a Python file named `plot_<nn>_<subject>.py` (the number orders the scripts of a folder). Sphinx-Gallery
runs it, captures its printed output and its figures, and offers it for download as a `.py` script and a `.ipynb`
notebook from the same source. Its first lines are its title and its metadata:

```text
"""
Modal analysis of a free plate
==============================

.. example-meta::
   :level: beginner
   :domain: Modal analysis
   :features: jax.grad
   :runtime: about 10 s

One or two sentences: what the reader learns, and the result checked.
"""
```

* `:level:` is one of `beginner`, `intermediate`, `advanced`, `research`; `:domain:` lists the domains, comma
  separated; `:runtime:` is the measured CPU time of the script. The badges under the title and the index of the
  examples by level are made from these lines.
* The text cells start with `# %%` and are reStructuredText: `:func:`, `:class:`, `:math:`, `:doc:`. Keep them
  short: one idea, then the code that does it, then what its output means.
* **Each script runs on its own.** DynaJAX has no mesher: a script builds its mesh with NumPy (a dozen lines,
  written in the script) or writes the deck it reads. It never imports a file of the repository outside `dyna_jax`.
* Lines of code are at most 88 characters (they are read in a narrow window and pasted without wrapping).
* A script prints the figures it claims, with their reference and the relative error, and draws its figures with
  Matplotlib (labels with units, a legend, a title). A script that renders with PyVista keeps `pyvista.OFF_SCREEN`
  (the build sets it) and calls `plotter.show()`: the scraper takes the image.
* A script takes less than a minute on one CPU, and says how long in its `:runtime:`. `tests/test_docs_site.py` runs
  the first steps in every check and the other scripts with `--slow` (`tools/check.sh --full`); the build of the site
  runs them all. After a change of the public API: `pytest tests/test_docs_site.py --slow`.

## A chapter of DynaJAX 101

The chapters of the learning path (`sources/learn/`) follow the same twelve headings, in this order, each a
`# %%` cell with a reST title: *Learning objectives*, *Prerequisites*, *Physical problem*, *Mathematical
formulation*, *Model description*, *Step-by-step implementation* (several cells), *Results and visualization*,
*Physical interpretation*, *Common mistakes*, *Exercises*, *Related API and theory*, *References*. A chapter uses
only what the chapters before it introduced, and introduces one notion at a time.

## A Markdown page

* Math: `$...$` inline and `$$...$$` displayed (MathJax). Equations are numbered with a label,
  `$$ ... $$ (eq-label)`, and referred to with `` {eq}`eq-label` ``.
* Links to the API: `` {py:func}`dyna_jax.analysis.static_analysis` ``,
  `` {py:class}`~dyna_jax.model.Setup` `` (the tilde shows the short name).
* Admonitions: `:::{note}`, `:::{warning}`, `:::{admonition} Differentiability` with `:class: dj-differentiable`
  for what a reader must know about the derivatives of an operation.
* **Every ```` ```python ```` block of a page runs**, in order, in one namespace per page (`tests/test_docs_site.py`).
  A block that only illustrates a signature is written ```` ```text ````; a shell command ```` ```bash ````.
* Lines of code are at most 88 characters; lines of prose are free (one sentence per line reads well in a diff).
* No backticks on the line that opens a backtick fence: ```` ```{list-table} The `mass=` values ```` ends the fence
  for CommonMark, and **everything after the table disappears without a warning** (the only symptom: "undefined
  label" warnings in other pages). Write the caption without backticks, or open the directive with a colon fence,
  `:::{list-table}`.
* An unresolved name outside `dyna_jax` (`jax.jit`, a type of a docstring) is shown as code without a link
  (`soft_reference` in `_ext/dyna_jax_docs.py`); a `dyna_jax.` name that does not resolve fails the build.

## An example: a notebook of `examples/`

The Examples section shows the notebooks of `examples/` and nothing else. To add or change one, edit the notebook
(text in English, sections `##`, what each result means), then write its page:

```bash
python tools/site/examples.py examples/usecase/CEA_homotopique.ipynb   # every notebook without an argument
```

* The tool runs the notebook when its code or its mesh changed (it then needs `nbclient`: `python -m pip install
  nbclient`), and keeps the outputs (`~/.cache/dyna_jax/site_examples`); a
  change of its text alone writes the page at once. The build of the site runs no notebook.
* Commit the notebook, its page and its figures together: `tests/test_site_examples.py` refuses a page that is not
  that of its notebook. A new notebook also has its line in `RELATED` of the tool (the pages to read next), its card
  and its line of the `toctree` in `docs/site/examples/index.md`.
* `tests/test_examples.py` checks the notebook itself: its mesh is read from a gmsh file of a `geom_*` folder, its
  lines of code are at most 88 characters, and it holds no saved output.

## Building and checking

```bash
tools/docs.sh            # the site, its scripts executed, every warning an error
tools/docs.sh --fast     # the prose and the API alone
tools/docs.sh --clean    # from scratch
python -m pytest tests/test_docs_site.py    # the scripts and the blocks of the pages, as check.sh runs them
```

The build is strict: an unknown page, an undefined label, a malformed table or a failing example stops it. The markup
warnings of the docstrings are counted and left out (the prose of the docstrings was written before the site; it is
migrated to the NumPy format package by package, see {doc}`docstrings`).
