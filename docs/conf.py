"""Sphinx configuration of the pywhibo documentation."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

import pywhibo  # noqa: E402

project = "pywhibo"
author = "Sandro Radovanović, Miloš Jovanović, Milan Vukićević"
copyright = "2026, " + author
release = pywhibo.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "auto_examples/*.ipynb",
                    "auto_examples/*.py", "auto_examples/*.zip", "auto_examples/*.json",
                    "auto_examples/*.md5"]

autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_validation_checks = set()

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}

# Set PYWHIBO_DOCS_OFFLINE=1 to build without fetching the intersphinx inventories.
if os.environ.get("PYWHIBO_DOCS_OFFLINE"):
    intersphinx_mapping = {}

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"plot_",
    "download_all_examples": False,
    "remove_config_comments": True,
    "within_subsection_order": "FileNameSortKey",
    "reference_url": {"pywhibo": None},
    "doc_module": ("pywhibo",),
    "backreferences_dir": "generated/backreferences",
}
# Set PYWHIBO_DOCS_SKIP_GALLERY=1 for a fast build without running the examples.
if os.environ.get("PYWHIBO_DOCS_SKIP_GALLERY"):
    sphinx_gallery_conf["plot_gallery"] = "False"

html_theme = "pydata_sphinx_theme"
html_title = f"pywhibo {release}"
html_static_path = ["_static"]
html_theme_options = {
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "github_url": "https://github.com/sandroradovanovic/pywhibo",
    "icon_links": [
        {"name": "PyPI", "url": "https://pypi.org/project/pywhibo/",
         "icon": "fa-brands fa-python"},
    ],
}

# ---------------------------------------------------------------------------
# Component tables, generated from the catalogue at build time
# ---------------------------------------------------------------------------

FAMILIES = {
    "tree": "Decision tree (classification)",
    "tree_regression": "Decision tree (regression)",
    "cluster": "Clustering",
    "hierarchical": "Hierarchical clustering",
    "density": "Density-based clustering",
    "consensus": "Consensus clustering",
    "explanation": "Explainable clustering",
    "rules": "Rule induction",
    "ensemble": "Ensembles",
    "ensemble_regression": "Ensembles (regression and gradient boosting)",
    "neighbors": "Nearest neighbours",
    "bayes": "Bayesian network classifiers",
}


def _cell(text):
    text = str(text).replace("\n", " ").strip()
    return text.replace("|", "\\|") or "-"


def write_component_tables():
    from pywhibo import catalogue

    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    for family in FAMILIES:
        entries = catalogue(family)
        lines = []
        by_sub_problem = {}
        for entry in entries:
            by_sub_problem.setdefault((entry.sub_problem, entry.parameter), []).append(entry)
        for (sub_problem, parameter), items in by_sub_problem.items():
            title = sub_problem[:1].upper() + sub_problem[1:]
            if parameter:
                title += f" (``{parameter}``)"
            lines += [title, "~" * len(title), "",
                      ".. list-table::", "   :header-rows: 1", "   :widths: 18 40 17 25", "",
                      "   * - Component", "     - Description", "     - Source",
                      "     - Searched parameters"]
            for entry in items:
                search = ", ".join(f"``{k}``: {v}" for k, v in entry.search.items())
                lines += [f"   * - ``{entry.name}``", f"     - {_cell(entry.description)}",
                          f"     - {_cell(entry.source)}", f"     - {_cell(search)}"]
            lines.append("")
        (out / f"components_{family}.rst").write_text("\n".join(lines) + "\n", encoding="utf-8")


write_component_tables()


# ---------------------------------------------------------------------------
# Docstring clean-up
# ---------------------------------------------------------------------------

import re  # noqa: E402

_FIELD = re.compile(r"^\s*[\w*, ]+ : ")
_TRAILING_UNDERSCORE = re.compile(r"(?<![`\w])([A-Za-z]\w*?)_(?=[\s,.)\]:;]|$)")


def _escape_trailing_underscores(app, what, name, obj, options, lines):
    """Escape ``name_`` outside literals, which reST would read as a link reference."""
    for i, line in enumerate(lines):
        prefix = ""
        if _FIELD.match(line):  # escape only the type part of "name_ : type"
            head, _, line = line.partition(" : ")
            prefix = head + " : "
        parts = line.split("``")
        for j in range(0, len(parts), 2):  # even parts are outside double backticks
            parts[j] = _TRAILING_UNDERSCORE.sub(r"\1\\_", parts[j])
        lines[i] = prefix + "``".join(parts)


def _skip_metadata_requests(app, what, name, obj, skip, options):
    if name.startswith("set_") and name.endswith("_request"):
        return True
    return skip


def setup(app):
    app.connect("autodoc-process-docstring", _escape_trailing_underscores)
    app.connect("autodoc-skip-member", _skip_metadata_requests)
