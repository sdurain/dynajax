"""Sphinx configuration of the DynaJAX documentation site (decision
``docs/decisions/2026-12-19-site-like-torch-fem.md``).

Build: ``tools/docs.sh`` (``--help`` for its options). The site documents the ``dyna_jax`` of this tree (first on
``sys.path``), on the CPU, in float64. Executable pages are Sphinx-Gallery scripts under ``docs/site/sources/``: they
run at build time and give the downloadable ``.py`` and ``.ipynb`` from the same source. ``DYNA_JAX_DOCS_EXECUTE=0``
skips their execution (a quick build of the prose, the figures left out).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE / "_ext")]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
if not os.environ.get("DISPLAY"):                 # no X server: EGL, without VTK's "bad X server" warning
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

import dyna_jax  # noqa: E402

# -- Project ------------------------------------------------------------------------------------------------------
project = "DynaJAX"
author = "Sacha Durain"
copyright = "2026, Sacha Durain"
release = dyna_jax.__version__
version = os.environ.get("DYNA_JAX_DOCS_VERSION", "dev")

# -- Extensions ---------------------------------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.extlinks",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
    "dyna_jax_docs",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "sources", "**/GALLERY_HEADER.rst", "**.ipynb_checkpoints", "api/_audit"]
templates_path = ["_templates"]
default_role = "dj"                       # `name` in the docstrings: a link when it resolves, code otherwise
nitpicky = False
suppress_warnings = ["myst.header", "config.cache", "ref.python"]

#: The repository on GitHub: the icon of the top bar and the role ``repo``, a link to a file of its branch ``main`` (a
#: fork gives its own by the workflow of the documentation).
REPOSITORY = (os.environ.get("DYNA_JAX_DOCS_REPOSITORY") or "https://github.com/sdurain/dynajax").rstrip("/")
extlinks = {"repo": (f"{REPOSITORY}/blob/main/%s", "%s")}

# -- MyST ---------------------------------------------------------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "fieldlist", "attrs_inline",
                          "attrs_block", "substitution", "tasklist"]
myst_heading_anchors = 3
myst_dmath_double_inline = True

# -- Math ---------------------------------------------------------------------------------------------------------
mathjax3_config = {
    "tex": {
        "macros": {
            "bm": [r"\boldsymbol{#1}", 1],
            "K": r"\mathbf{K}", "M": r"\mathbf{M}", "C": r"\mathbf{C}",
            "uu": r"\mathbf{u}", "ff": r"\mathbf{f}", "dd": r"\mathrm{d}",
            "grad": r"\nabla", "tr": r"\operatorname{tr}",
        }
    }
}

# -- Autodoc and autosummary --------------------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = True
autosummary_ignore_module_all = False
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": False}
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_preserve_defaults = True
autodoc_class_signature = "mixed"
add_module_names = False
python_use_unqualified_type_names = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True

# -- Bibliography -------------------------------------------------------------------------------------------------
bibtex_bibfiles = ["references.bib"] + sorted(str(p.relative_to(HERE)) for p in (HERE / "_bib").glob("*.bib"))
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"
bibtex_footbibliography_header = "**References**"      # read by docutils and by MyST alike

# -- Sphinx-Gallery -----------------------------------------------------------------------------------------------
EXECUTE = os.environ.get("DYNA_JAX_DOCS_EXECUTE", "1") != "0"

sphinx_gallery_conf = {
    "examples_dirs": ["sources/checks"],
    "gallery_dirs": ["verification/checks"],
    "filename_pattern": r"/(plot|tutorial)_",
    "ignore_pattern": r"/_",
    "plot_gallery": EXECUTE,
    "abort_on_example_error": True,
    "only_warn_on_example_error": False,
    "download_all_examples": False,
    "within_subsection_order": "FileNameSortKey",
    "doc_module": ("dyna_jax",),
    "backreferences_dir": "api/backreferences",
    "prefer_full_module": set(),
    "reference_url": {"dyna_jax": None},
    "image_scrapers": ("dyna_jax_docs.view_scraper", "matplotlib", "dyna_jax_docs.pyvista_scraper"),
    "reset_modules": ("matplotlib", "dyna_jax_docs.reset_pyvista"),
    "remove_config_comments": True,
    "min_reported_time": 2,
    "show_memory": False,
    "show_signature": False,
    "thumbnail_size": (640, 400),
    "default_thumb_file": str(HERE / "_static" / "thumb-default.png"),
    "capture_repr": ("_repr_html_", "__repr__"),
    "first_notebook_cell": ("# DynaJAX example: run it where `import dyna_jax` works\n"
                            "# (pip install -e '.[view]' from a clone of the repository)."),
    "matplotlib_animations": False,
    "parallel": int(os.environ.get("DYNA_JAX_DOCS_JOBS", "1")),
}

# -- HTML ---------------------------------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "DynaJAX"
html_static_path = ["_static"]
html_css_files = ["dynajax.css"]
html_favicon = "_static/favicon.svg"
html_last_updated_fmt = "%d %b %Y"
html_show_sourcelink = False
html_copy_source = True
#: The address where the versions are published (``https://<owner>.github.io/<repository>``), set by the workflow of
#: the documentation (``.github/workflows/docs.yml``); empty for a local build, which has no version switcher.
BASEURL = os.environ.get("DYNA_JAX_DOCS_BASEURL", "").rstrip("/")
html_baseurl = f"{BASEURL}/{version}/" if BASEURL else ""

html_theme_options = {
    "logo": {
        "image_light": "_static/logo-light.svg",
        "image_dark": "_static/logo-dark.svg",
        "text": "DynaJAX",
        "alt_text": "DynaJAX: differentiable structural dynamics in JAX",
    },
    "navbar_align": "left",
    "navbar_start": ["navbar-logo"],
    "navbar_center": [],                       # one menu, on the left (_templates/sidebar-global.html)
    "navbar_persistent": [],                   # the search as an icon (Ctrl+K still opens it)
    "navbar_end": (["version-switcher"] if BASEURL else []) + ["search-button", "theme-switcher",
                                                               "navbar-icon-links"],
    "show_version_warning_banner": False,
    "show_toc_level": 2,
    "navigation_depth": 3,
    "show_nav_level": 1,
    "collapse_navigation": False,
    "secondary_sidebar_items": ["page-toc", "sg_download_links", "sg_launcher_links"],
    "footer_start": ["copyright"],
    "footer_center": [],
    "footer_end": ["last-updated"],
    "pygments_light_style": "github-light",
    "pygments_dark_style": "github-dark",
    "search_bar_text": "Search the docs...",
    "back_to_top_button": True,
}
if BASEURL:                               # one switcher.json at the root of the published site, for every version
    html_theme_options.update(switcher={"json_url": f"{BASEURL}/switcher.json", "version_match": version},
                              check_switcher=False)
html_sidebars = {"**": ["sidebar-global"]}
html_theme_options["icon_links"] = [{"name": "GitHub", "url": REPOSITORY, "icon": "fa-brands fa-github"}]
python_maximum_signature_line_length = 88  # one parameter per line on the API pages when the signature is long
html_context = {"default_mode": "auto"}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
