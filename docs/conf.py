"""Sphinx configuration for the gaknot documentation.

Build with ``make docs`` inside a Sage environment. autodoc imports the
package, so the ``.sage`` sources must first be preparsed into ``.py``
files; ``make docs`` runs ``make build`` for this.
"""

import difflib
import functools
import inspect
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"
sys.path.insert(0, str(SOURCE))

if not (SOURCE / "gaknot" / "core" / "gaknot.py").exists():
    raise RuntimeError(
        "The Sage sources are not preparsed. Run `make docs`, or `make build` "
        "before calling sphinx-build directly."
    )

with open(ROOT / "pyproject.toml", "rb") as handle:
    _PROJECT = tomllib.load(handle)["project"]

# -- Project information -----------------------------------------------------

project = "gaknot"
author = "Wojciech Politarczyk and Maria Marchwicka"
copyright = "the gaknot authors"
release = _PROJECT["version"]
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.linkcode",
]

exclude_patterns = ["_build"]
templates_path = []

# Docstrings use Google-style sections, rendered by napoleon.
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

autodoc_member_order = "bysource"
# Show the class docstring followed by the __init__ docstring, which
# documents the constructor arguments.
autoclass_content = "both"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# -- HTML output -------------------------------------------------------------

html_theme = "alabaster"
html_title = f"gaknot {release}"
html_theme_options = {
    "description": "Invariants of generalized algebraic knots",
    "github_user": "wpolitarczyk",
    "github_repo": "gaknot",
    "fixed_sidebar": True,
}

# -- Names imported by the Sage preparser ------------------------------------
#
# ``sage --preparse`` adds ``from sage.all_cmdline import *`` to every
# module, so each module namespace also holds Sage's own objects, many of
# them lazy imports. Document only objects defined in gaknot.


def _is_foreign(obj):
    """Return whether ``obj`` comes from outside gaknot."""
    from sage.misc.lazy_import import LazyImport

    if isinstance(obj, LazyImport):
        return True
    module = getattr(obj, "__module__", None)
    return not (isinstance(module, str) and module.startswith("gaknot"))


from sphinx.ext.autodoc import ModuleDocumenter


class GaknotModuleDocumenter(ModuleDocumenter):
    """Module documenter that never inspects Sage's imported names.

    Filtering in ``autodoc-skip-member`` would be too late: autodoc reads
    each member's docstring first, which resolves lazy imports, and some of
    them fail when an optional Sage package is missing.
    """

    def get_module_members(self):
        members = super().get_module_members()
        return {
            name: member for name, member in members.items()
            if not _is_foreign(member.object)
        }


# -- Links to the Sage sources on GitHub -------------------------------------
#
# The importable ``.py`` files are generated, so ``viewcode`` would show
# preparsed code. Link each object to its ``.sage`` source instead. The
# preparser inserts a few lines after the module docstring and rewrites
# numeric literals in place, so line numbers are mapped through a diff.

GITHUB = "https://github.com/wpolitarczyk/gaknot"


@functools.cache
def _revision():
    """Return the commit to link to, or ``master`` outside a checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "master"


@functools.cache
def _line_map(python_path):
    """Map line numbers of a preparsed ``.py`` file to its ``.sage`` file.

    Returns ``(sage_path, mapping)``, or ``(python_path, None)`` when the
    module has no ``.sage`` source.
    """
    sage_path = python_path.with_suffix(".sage")
    if not sage_path.exists():
        return python_path, None
    python_lines = python_path.read_text(encoding="utf-8").splitlines()
    sage_lines = sage_path.read_text(encoding="utf-8").splitlines()
    matcher = difflib.SequenceMatcher(None, python_lines, sage_lines, autojunk=False)
    mapping = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for offset in range(i2 - i1):
                mapping[i1 + offset + 1] = j1 + offset + 1
    return sage_path, mapping


def _unwrap(obj):
    if isinstance(obj, property):
        obj = obj.fget
    if isinstance(obj, functools.cached_property):
        obj = obj.func
    return inspect.unwrap(obj)


def linkcode_resolve(domain, info):
    """Return the GitHub URL of an object's source, or None."""
    if domain != "py" or not info.get("module"):
        return None
    obj = sys.modules.get(info["module"])
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    try:
        obj = _unwrap(obj)
        path = Path(inspect.getsourcefile(obj)).resolve()
        lines, start = inspect.getsourcelines(obj)
    except (OSError, TypeError):
        return None
    if SOURCE not in path.parents:
        return None
    path, mapping = _line_map(path)
    end = start + len(lines) - 1
    if mapping is not None:
        if start not in mapping or end not in mapping:
            return None
        start, end = mapping[start], mapping[end]
    relative = path.relative_to(ROOT).as_posix()
    return f"{GITHUB}/blob/{_revision()}/{relative}#L{start}-L{end}"


# -- Module summaries ----------------------------------------------------------
#
# ``.. gaknot-module:: gaknot.invariants.signature`` documents one module on
# a topic page: its docstring, a table of its public classes and functions
# with their one-line summaries, then the full entries in source order. The
# table is computed from the module, so it never falls out of date.

from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective


def _public_definitions(module):
    """Return the public classes and functions defined in ``module``."""
    found = []
    for name, obj in vars(module).items():
        if name.startswith("_") or _is_foreign(obj):
            continue
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        if not (inspect.isclass(obj) or inspect.isfunction(obj)):
            continue
        try:
            line = inspect.getsourcelines(obj)[1]
        except (OSError, TypeError):
            line = 0
        found.append((line, name, obj))
    return [(name, obj) for _, name, obj in sorted(found)]


class GaknotModuleDirective(SphinxDirective):
    """Document a module with a summary table and its public definitions."""

    required_arguments = 1
    option_spec = {"no-summary": directives.flag}

    def run(self):
        import importlib

        name = self.arguments[0]
        module = importlib.import_module(name)
        definitions = _public_definitions(module)
        lines = [f".. automodule:: {name}", "   :no-members:", ""]
        classes = [n for n, obj in definitions if inspect.isclass(obj)]
        functions = [n for n, obj in definitions if inspect.isfunction(obj)]
        if "no-summary" not in self.options:
            for title, names in (("Classes", classes), ("Functions", functions)):
                if not names:
                    continue
                lines += [f".. rubric:: {title}", "", ".. autosummary::",
                          "   :nosignatures:", ""]
                # automodule above makes this module current.
                lines += [f"   ~{member}" for member in names]
                lines.append("")
        for member, obj in definitions:
            kind = "autoclass" if inspect.isclass(obj) else "autofunction"
            lines += [f".. {kind}:: {name}.{member}", ""]
        return self.parse_text_to_nodes("\n".join(lines))


# -- Bibliography ------------------------------------------------------------
#
# ``.. gaknot-bibliography::`` turns the bibliography section of README.md
# into reST citations, so docstrings can cite ``[BCP-II]_`` and the README
# stays the single source of the references.

import re


def _markdown_inline_to_rest(text):
    """Convert the inline Markdown used in the README bibliography to reST."""
    text = re.sub(r"`([^`]+)`", r"``\1``", text)
    return re.sub(r"\[\[([^\]]+)\]\(([^)]+)\)\]", r"`\1 <\2>`__", text)


def readme_bibliography():
    """Return ``(introduction, entries)`` from the README bibliography.

    Each entry is ``(key, citation, notes)``, with the text still in the
    README's Markdown.
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Bibliography\n", 1)[1].split("\n## ", 1)[0]
    introduction, _, body = section.strip().partition("\n\n- ")
    entries = []
    for item in ("- " + body).split("\n- ")[0:]:
        item = item.removeprefix("- ")
        match = re.match(r"\*\*\[([^\]]+)\]\*\*\s*(.*)", item, re.S)
        if match is None:
            raise ValueError(f"Unexpected README bibliography entry: {item[:60]!r}")
        key, rest = match.groups()
        paragraphs = [" ".join(part.split()) for part in rest.split("\n\n")]
        entries.append((key, paragraphs[0], paragraphs[1:]))
    return " ".join(introduction.split()), entries


class GaknotBibliographyDirective(SphinxDirective):
    """Emit the README bibliography as reST citations."""

    def run(self):
        introduction, entries = readme_bibliography()
        lines = [_markdown_inline_to_rest(introduction), ""]
        for key, citation, notes in entries:
            lines += [f".. [{key}] {_markdown_inline_to_rest(citation)}", ""]
            for note in notes:
                lines += [f"   {_markdown_inline_to_rest(note)}", ""]
        return self.parse_text_to_nodes("\n".join(lines))


def setup(app):
    app.add_autodocumenter(GaknotModuleDocumenter, override=True)
    app.add_directive("gaknot-module", GaknotModuleDirective)
    app.add_directive("gaknot-bibliography", GaknotBibliographyDirective)
