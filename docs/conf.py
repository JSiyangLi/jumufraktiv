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
nb_merge_streams = True
myst_enable_extensions = ["dollarmath"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "conf.py", "dev"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# `html_theme` and `html_static_path` are set above. A second assignment here would
# override them.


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
