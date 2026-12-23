"""The release check compares a tag with the package version and changelog."""

import pytest

from scripts.release_check import (
    ROOT,
    absolute_links,
    changelog_section,
    check,
    main,
    package_version,
    pyproject_version,
)


@pytest.fixture
def project(tmp_path):
    """A copy of the files the release check reads, at version 2.0.0."""
    (tmp_path / "src" / "gaknot").mkdir(parents=True)
    version = pyproject_version()
    for name in ("pyproject.toml", "README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        (tmp_path / name).write_text(text.replace(version, "2.0.0"), encoding="utf-8")
    (tmp_path / "src" / "gaknot" / "__init__.py").write_text(
        '"""gaknot."""\n\n__version__ = \'2.0.0\'\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## Unreleased\n\n- Pending.\n\n"
        "## 2.0.0 - 2027-01-01\n\n### Added\n\n- A [note](notes/x.tex) and"
        " [docs](https://example.org).\n\n## 1.0.0 - 2026-01-01\n\n- First.\n",
        encoding="utf-8")
    return tmp_path


def test_the_repository_versions_agree():
    assert package_version() == pyproject_version()
    version, problems = check(f"v{pyproject_version()}")
    assert problems == []


def test_a_consistent_tag_passes(project):
    assert check("v2.0.0", project) == ("2.0.0", [])


@pytest.mark.parametrize("tag", ["2.0.0", "v2.0", "v2.0.0rc1", "release-2.0.0"])
def test_malformed_tags_are_rejected(project, tag):
    version, problems = check(tag, project)
    assert version is None and "vX.Y.Z" in problems[0]


def test_every_mismatch_is_reported(project):
    version, problems = check("v2.1.0", project)
    assert version == "2.1.0"
    assert len(problems) == 4
    assert any("pyproject.toml" in p for p in problems)
    assert any("__version__" in p for p in problems)
    assert any("README.md" in p for p in problems)
    assert any("CHANGELOG.md" in p for p in problems)


def test_the_changelog_section_stops_at_the_next_release(project):
    section = changelog_section("2.0.0", project)
    assert section.startswith("### Added")
    assert "First." not in section and "Pending." not in section
    assert changelog_section("3.0.0", project) is None


def test_relative_links_point_at_the_tag():
    text = "See [a](notes/x.tex), [b](https://example.org) and [c](#here)."
    assert absolute_links(text, "owner/repo", "v2.0.0") == (
        "See [a](https://github.com/owner/repo/blob/v2.0.0/notes/x.tex),"
        " [b](https://example.org) and [c](#here).")


def test_main_writes_notes_for_the_current_version(tmp_path, capsys):
    notes = tmp_path / "notes.md"
    assert main([f"v{pyproject_version()}", "--notes", str(notes)]) == 0
    assert notes.read_text(encoding="utf-8").strip()
    assert main(["v0.0.1"]) == 1
    assert "error:" in capsys.readouterr().err
