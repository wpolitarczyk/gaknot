"""Citations in docstrings and documentation pages exist in the bibliography."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CITATION = re.compile(r"\[([A-Za-z][A-Za-z0-9-]*)\]_")
ENTRY = re.compile(r"^\.\. \[([^\]]+)\] ", re.M)
BIBLIOGRAPHY = ROOT / "docs" / "references.rst"


def _bibliography_keys():
    return ENTRY.findall(BIBLIOGRAPHY.read_text(encoding="utf-8"))


def _cited_keys():
    sources = [*ROOT.glob("src/gaknot/**/*.sage"), *ROOT.glob("docs/**/*.rst"),
               ROOT / "src" / "gaknot" / "__init__.py",
               ROOT / "src" / "gaknot" / "utils" / "utility.py"]
    cited = {}
    for path in sources:
        if "legacy" in path.parts:
            continue
        for key in CITATION.findall(path.read_text(encoding="utf-8")):
            cited.setdefault(key, path.relative_to(ROOT).as_posix())
    return cited


def test_bibliography_keys_are_unique():
    keys = _bibliography_keys()
    assert keys, "docs/references.rst has no bibliography entries"
    assert len(keys) == len(set(keys))


def test_every_citation_is_in_the_bibliography():
    known = set(_bibliography_keys())
    missing = {key: where for key, where in _cited_keys().items() if key not in known}
    assert not missing, f"Citations missing from docs/references.rst: {missing}"


def test_every_bibliography_entry_is_cited():
    # Sphinx warns about unreferenced citations, which fails `make docs`.
    unused = set(_bibliography_keys()) - set(_cited_keys())
    assert not unused, f"Bibliography entries cited nowhere: {sorted(unused)}"
