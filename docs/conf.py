"""
Configuration file for the Sphinx documentation builder.
"""

# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from importlib.metadata import version as get_version

from sphinx_astropy.conf.v2 import *

project = "bagpipes-extended"
copyright = "2026, Peter J. Watson"
author = "Peter J. Watson"

release: str = get_version("bagpipes-extended")
# for example take major/minor
version: str = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

automodapi_inheritance_diagram = False

# Avoid ambiguous section headings, prefix with document name
autosectionlabel_prefix_document = True

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = []
html_theme_options = {
    "github_url": "https://github.com/PJ-Watson/bagpipes-extended",
    "collapse_navigation": True,
    "navigation_depth": 2,
    "show_nav_level": 2,
    "show_toc_level": 2,
    "use_edit_page_button": False,
}

# Don't show typehints in description or signature
autodoc_typehints = "none"
autodoc_member_order = "bysource"

# Create xrefs for parameter types in docstrings
numpydoc_xref_param_type = True
# Don't make a table of contents for all class methods and attributes
numpydoc_class_members_toctree = False
# Don't show all class members in the methods and attributes list
numpydoc_show_class_members = False
# Don't show inherited class members either
numpydoc_show_inherited_class_members = False

intersphinx_mapping |= {
    "bagpipes": ("https://bagpipes.readthedocs.io/en/latest", None),
}

# Any `...` defaults to a link
default_role = "autolink"
