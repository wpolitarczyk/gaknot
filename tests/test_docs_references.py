"""Citations in docstrings and documentation pages exist in the README."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CITATION = re.compile(r"\[([A-Za-z][A-Za-z0-9-]*)\]_")
ENTRY = re.compile(r"^- \*\*\[([^\]]+)\]\*\*", re.M)


def _readme_keys():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Bibliography\n", 1)[1].split("\n## ", 1)[0]
    return ENTRY.findall(section)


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


def test_readme_bibliography_keys_are_unique():
    keys = _readme_keys()
    assert keys, "README.md has no bibliography entries"
    assert len(keys) == len(set(keys))


def test_every_citation_is_in_the_readme_bibliography():
    known = set(_readme_keys())
    missing = {key: where for key, where in _cited_keys().items() if key not in known}
    assert not missing, f"Citations missing from README.md's bibliography: {missing}"


def test_every_bibliography_entry_is_cited():
    # Sphinx warns about unreferenced citations, which fails `make docs`.
    unused = set(_readme_keys()) - set(_cited_keys())
    assert not unused, f"README.md bibliography entries cited nowhere: {sorted(unused)}"
