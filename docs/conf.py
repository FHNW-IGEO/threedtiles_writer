"""Sphinx configuration for the threedtiles-writer documentation."""

from __future__ import annotations

import os
import sys
from datetime import datetime

# -- Path setup --------------------------------------------------------------
# Make the package importable for autodoc when building from a source checkout
# (Read the Docs installs the package via pip, but this keeps local builds
# working without an editable install). The package uses a ``src`` layout.
sys.path.insert(0, os.path.abspath("../src"))

# -- Project information -----------------------------------------------------
project = "threedtiles-writer"
author = "Jonas Meyer"
copyright = (
    f"{datetime.now():%Y}, FHNW University of Applied Sciences and Arts "
    "Northwestern Switzerland, Institute of Geomatics"
)

# Pull the version from the installed/importable package when possible.
try:
    from threedtiles_writer import __version__ as _version

    release = _version
except Exception:  # pragma: no cover - fallback for partial environments
    release = "0.1.0"

version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Allow both reStructuredText and Markdown source files.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "show-inheritance": True,
}

# The package and its core runtime dependencies are installed in the docs build
# (see docs/requirements.txt and .readthedocs.yaml), so nothing needs mocking.
# The optional extras (trimesh, laspy, plyfile) are imported lazily inside
# functions and are not needed for autodoc to import the package.
autodoc_mock_imports = []

# -- Napoleon (NumPy-style docstrings) ---------------------------------------
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True

# -- Intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# -- todo extension ----------------------------------------------------------
todo_include_todos = False

# -- HTML output -------------------------------------------------------------
html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_title = f"{project} {release}"
html_theme_options = {
    "repository_url": "https://github.com/FHNW-IGEO/threedtiles_writer",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,       # GitHub icon (top right)
    "use_issues_button": True,
    "use_download_button": True,         # download page as .rst / PDF
    "show_toc_level": 2,                 # depth of the "Contents" sidebar on the right
    "navigation_with_keys": False,
    "home_page_in_toc": True,
}

# -- MyST --------------------------------------------------------------------
myst_enable_extensions = [
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3
