# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys
from pathlib import Path

import jupytext

# Add the repository root to the Python path
sys.path.insert(0, os.path.abspath(".."))
# The extension of this site that builds the pages on the Lean proofs.
sys.path.insert(0, os.path.abspath("_ext"))

from jumufraktiv import __version__

project = "jumufraktiv"
copyright = "2026, Si-Yang Li, Josh Speagle"
author = "Si-Yang Li, Josh Speagle"
release = __version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # for NumPy/Google docstrings
    "sphinx.ext.viewcode",  # optional: links to source
    "myst_nb",  # the tutorials
    "sphinx_copybutton",  # copies a code block without its prompts
    "sphinx_design",  # cards and buttons
    "proofs",  # docs/_ext/proofs.py
]

# -- Tutorials ---------------------------------------------------------------
# The tutorials are Python scripts in Jupytext's percent format. MyST-NB runs them
# while the site is built, so the numbers and figures on the pages come from the
# code in this repository and no output is stored in it. A cell that raises stops
# the build. Results are cached in docs/_build, and a tutorial runs again when its
# own code changes. Set JUMUFRAKTIV_DOCS_EXECUTE=off to build the pages without output.
nb_custom_formats = {".py": ["jupytext.reads", {"fmt": "py:percent"}]}
nb_execution_mode = os.environ.get("JUMUFRAKTIV_DOCS_EXECUTE", "cache")
nb_execution_timeout = 900  # seconds per cell
nb_execution_raise_on_error = True
nb_execution_show_tb = True
nb_merge_streams = True
myst_enable_extensions = ["dollarmath"]

# The copy button is on code, and skips the prompts and output of docstring examples.
copybutton_selector = "div:not(.output) > div.highlight pre"
copybutton_exclude = ".linenos, .gp, .go"

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

templates_path = ["_templates"]
# A `.py` file in this folder is a tutorial to MyST-NB, and these two are not.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "conf.py", "_ext", "dev"]


# -- Options for HTML output -------------------------------------------------
# https://pradyunsg.me/furo/customisation/

html_theme = "furo"
html_title = "jumufraktiv"
html_logo = "_static/jumufraktiv_logo.png"
html_favicon = "_static/jumufraktiv_logo.png"
html_static_path = ["_static"]
html_css_files = ["jumufraktiv.css"]

_repository = "https://github.com/JSiyangLi/jumufraktiv"

# The purple is the logo's, darker on a light page and lighter on a dark one so that
# text in it is readable. `docs/tutorials/matplotlibrc` uses it for the figures.
html_theme_options = {
    # A link to the source of every page, scripts of the tutorials included.
    "source_repository": f"{_repository}/",
    "source_branch": "main",
    "source_directory": "docs/",
    "top_of_page_buttons": ["view"],
    "footer_icons": [{"name": "GitHub", "url": _repository, "html": "GitHub"}],
    "light_css_variables": {
        "color-brand-primary": "#5E3F8C",
        "color-brand-content": "#6B4C9A",
        "color-brand-visited": "#7A5BA8",
        "mystnb-source-margin-color": "var(--color-brand-primary)",
    },
    "dark_css_variables": {
        "color-brand-primary": "#C3ADE3",
        "color-brand-content": "#B79CDC",
        "color-brand-visited": "#A78BD0",
        "color-link-underline": "var(--color-foreground-border)",
        "mystnb-source-margin-color": "var(--color-brand-primary)",
    },
}


def write_notebooks(app, exception):
    """Put each tutorial beside its page as a notebook without output."""
    if exception is None and app.builder.name == "html":
        for script in Path(app.srcdir, "tutorials").glob("*.py"):
            notebook = jupytext.read(script, fmt="py:percent")
            jupytext.write(
                notebook, Path(app.outdir, "tutorials", f"{script.stem}.ipynb")
            )


def setup(app):
    """Connect the function above to the end of the build."""
    app.connect("build-finished", write_notebooks)
