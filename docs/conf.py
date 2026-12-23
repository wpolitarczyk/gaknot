"""Sphinx configuration for the gaknot documentation.

Build with ``make docs`` inside a Sage environment. autodoc imports the
package, so the ``.sage`` sources must first be preparsed into ``.py``
files; ``make docs`` runs ``make build`` for this.
"""

import difflib
import functools
import inspect
import json
import os
import shutil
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
    "myst_nb",
]

exclude_patterns = ["_build"]

# -- Markdown and notebooks ---------------------------------------------------
#
# The guide, the tutorials and the changelog are Markdown, read by MyST.
# Their text is not copied into ``docs/``: the guide pages and the changelog
# hold markers that ``expand_markers`` replaces with sections of the README
# and with CHANGELOG.md, and ``generate_tutorials`` copies the notebooks into
# ``docs/tutorials/`` (ignored by git) without their outputs.

myst_enable_extensions = ["dollarmath"]
nb_execution_mode = "off"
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
    """Return the commit to link to, or ``master`` outside a checkout.

    ``GAKNOT_DOCS_REVISION`` overrides it, for builds (such as CI containers)
    where git is missing or refuses the checkout.
    """
    if os.environ.get("GAKNOT_DOCS_REVISION"):
        return os.environ["GAKNOT_DOCS_REVISION"]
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

from sphinx.util import logging

logger = logging.getLogger(__name__)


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


# -- Guide, tutorials, notes and changelog -------------------------------------

DOCS = ROOT / "docs"
TUTORIALS = DOCS / "tutorials"
NOTES_PDF = DOCS / "_build" / "notes"
NOTES = {
    "ga-torsion": "Metabelian Alexander torsion of GA-knots",
    "ga-twisted-sliceness": "Twisted Alexander obstructions to sliceness for GA-knots",
}


def _blob(path, anchor=""):
    """Return the GitHub URL of a repository file at the documented commit."""
    return f"{GITHUB}/blob/{_revision()}/{path}{anchor}"


def _rewrite_links(text, source, document):
    """Point the relative links of a Markdown file at the documentation.

    ``source`` is the repository path of the file the text comes from, and
    ``document`` the path, relative to ``docs/``, of the page it appears on.
    Links to notebooks and to the notebook index go to the tutorial pages,
    links to CHANGELOG.md to the changelog page, and every other relative
    link to the file on GitHub. Bracketed citation keys in code spans, such
    as ``[MP18]``, link to the references page.
    """
    here = (DOCS / document).parent

    def target(match):
        url = match.group(1)
        if re.match(r"[a-z]+:", url):
            return match.group(0)
        path, _, anchor = url.partition("#")
        anchor = f"#{anchor}" if anchor else ""
        if not path:
            return f"]({_blob(source, anchor)})"
        resolved = (ROOT / source).parent.joinpath(path).resolve()
        relative = resolved.relative_to(ROOT).as_posix()
        page = None
        if relative.startswith("notebooks/") and relative.endswith(".ipynb"):
            page = TUTORIALS / resolved.name
        elif relative == "notebooks/README.md" and not anchor:
            page = TUTORIALS / "index.md"
        elif relative == "CHANGELOG.md" and not anchor:
            page = DOCS / "changelog.md"
        if page is not None:
            return f"]({Path(os.path.relpath(page, here)).as_posix()})"
        return f"]({_blob(relative.rstrip('/') + ('/' if resolved.is_dir() else ''), anchor)})"

    text = re.sub(r"\]\(([^)\s]+)\)", target, text)
    references = Path(os.path.relpath(DOCS / "references.rst", here)).as_posix()
    return re.sub(r"`\[([A-Z][A-Za-z-]*\d*)\]`", rf"[[\1]]({references})", text)


def _readme_section(title):
    """Return the README section with this heading, its heading made ``##``."""
    lines = (ROOT / "README.md").read_text(encoding="utf-8").split("\n")
    for start, line in enumerate(lines):
        match = re.match(r"(#+) (.*)", line)
        if match and match.group(2).strip() == title:
            level = len(match.group(1))
            break
    else:
        raise ValueError(f"README has no section titled {title!r}.")
    end, fenced = len(lines), False
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"(#+) ", lines[index])
        if match and len(match.group(1)) <= level:
            end = index
            break
    section, fenced = [], False
    for line in lines[start:end]:
        if line.startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"(#+)( .*)", line)
        if match:
            line = "#" * (len(match.group(1)) - level + 2) + match.group(2)
        section.append(line)
    return "\n".join(section).strip() + "\n"


def _note_link(name):
    """Return a link to the PDF of a note, or to its source without LaTeX."""
    pdf = NOTES_PDF / f"{name}.pdf"
    if pdf.exists():
        return f"{{download}}`PDF <{pdf.relative_to(DOCS).as_posix()}>` and [LaTeX source]({_blob(f'notes/{name}.tex')})"
    return f"[LaTeX source]({_blob(f'notes/{name}.tex')}) (the PDF is built when ``latexmk`` is available)"


def expand_markers(app, docname, source):
    """Replace the include markers of a Markdown page (``source-read``).

    ``<!-- readme: Title -->`` becomes that README section,
    ``<!-- include: PATH -->`` the whole file, and ``<!-- note: NAME -->`` a
    link to the note's PDF.
    """
    document = app.env.doc2path(docname, base=False)
    if not str(document).endswith(".md"):
        return

    def replace(match):
        kind, argument = match.group(1), match.group(2).strip()
        if kind == "readme":
            return _rewrite_links(_readme_section(argument), "README.md", document)
        if kind == "include":
            text = (ROOT / argument).read_text(encoding="utf-8")
            return _rewrite_links(text, argument, document)
        return _note_link(argument)

    source[0] = re.sub(r"<!-- (readme|include|note): (.+?) -->", replace, source[0])


def _write_if_changed(path, text):
    """Write ``text`` to ``path`` unless it already holds exactly that."""
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def generate_tutorials(app):
    """Copy the notebooks into ``docs/tutorials/`` without their outputs.

    Code cells lose their outputs and execution counts, so the pages show
    the code as committed. Markdown links are rewritten as for the guide,
    and the notebook index becomes ``tutorials/index.md``.
    """
    TUTORIALS.mkdir(exist_ok=True)
    names = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                cell["outputs"], cell["execution_count"] = [], None
            elif cell["cell_type"] == "markdown":
                text = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                cell["source"] = _rewrite_links(text, f"notebooks/{path.name}", f"tutorials/{path.name}")
        _write_if_changed(TUTORIALS / path.name, json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
        names.append(path.stem)
    index = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    index = _rewrite_links(index, "notebooks/README.md", "tutorials/index.md")
    index += "\n```{toctree}\n:hidden:\n\n" + "\n".join(names) + "\n```\n"
    _write_if_changed(TUTORIALS / "index.md", index)


def build_notes(app):
    """Build the PDFs of the notes with ``latexmk``, when it is installed."""
    if shutil.which("latexmk") is None:
        logger.info("latexmk not found: the notes page links to the LaTeX sources.")
        return
    NOTES_PDF.mkdir(parents=True, exist_ok=True)
    for name in NOTES:
        tex, pdf = ROOT / "notes" / f"{name}.tex", NOTES_PDF / f"{name}.pdf"
        if pdf.exists() and pdf.stat().st_mtime >= tex.stat().st_mtime:
            continue
        result = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
             f"-outdir={NOTES_PDF}", str(tex)],
            cwd=tex.parent, capture_output=True, text=True,
        )
        if result.returncode != 0:
            logger.warning(f"latexmk failed on notes/{name}.tex:\n{result.stdout[-2000:]}")


def setup(app):
    app.connect("builder-inited", generate_tutorials)
    app.connect("builder-inited", build_notes)
    app.connect("source-read", expand_markers)
    app.add_autodocumenter(GaknotModuleDocumenter, override=True)
    app.add_directive("gaknot-module", GaknotModuleDirective)
    app.add_directive("gaknot-bibliography", GaknotBibliographyDirective)
