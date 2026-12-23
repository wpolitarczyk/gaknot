"""Check a release tag against the package and write its release notes.

Usage::

    python scripts/release_check.py v1.3.0 [--notes PATH] [--repository OWNER/NAME]

The tag must have the form ``vX.Y.Z``, and ``X.Y.Z`` must be the version in
``pyproject.toml``, ``__version__`` in ``src/gaknot/__init__.py`` and the
suggested citation in ``README.md``. ``CHANGELOG.md`` must have a section
``## X.Y.Z - DATE``; its body becomes the release notes, with relative links
pointed at the tagged files on GitHub. Exits with status 1 and a list of
problems when a check fails.
"""

import argparse
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

ROOT = Path(__file__).resolve().parent.parent
TAG = re.compile(r"v(\d+\.\d+\.\d+)")


def pyproject_version(root=ROOT):
    """Return the version in ``pyproject.toml``."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(text)["project"]["version"]
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return match.group(1) if match else None


def package_version(root=ROOT):
    """Return ``__version__`` from ``src/gaknot/__init__.py``."""
    text = (root / "src" / "gaknot" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r"""^__version__\s*=\s*['"]([^'"]+)['"]""", text, re.M)
    return match.group(1) if match else None


def changelog_section(version, root=ROOT):
    """Return the body of the ``## VERSION`` section of CHANGELOG.md, or None."""
    lines = (root / "CHANGELOG.md").read_text(encoding="utf-8").split("\n")
    heading = re.compile(rf"## {re.escape(version)}(\s+-\s+.*)?\s*$")
    for start, line in enumerate(lines):
        if heading.fullmatch(line):
            break
    else:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
               len(lines))
    return "\n".join(lines[start + 1:end]).strip() + "\n"


def absolute_links(text, repository, tag):
    """Point relative Markdown links at the files of ``tag`` on GitHub."""
    base = f"https://github.com/{repository}/blob/{tag}/"

    def target(match):
        url = match.group(1)
        if re.match(r"[a-z][a-z0-9+.-]*:", url) or url.startswith("#"):
            return match.group(0)
        return f"]({base}{url.removeprefix('./')})"

    return re.sub(r"\]\(([^)\s]+)\)", target, text)


def check(tag, root=ROOT):
    """Return ``(version, problems)`` for ``tag``."""
    match = TAG.fullmatch(tag)
    if match is None:
        return None, [f"Tag {tag!r} does not have the form vX.Y.Z."]
    version = match.group(1)
    problems = []
    found = pyproject_version(root)
    if found != version:
        problems.append(f"pyproject.toml has version {found!r}, the tag {version!r}.")
    found = package_version(root)
    if found != version:
        problems.append(f"src/gaknot/__init__.py has __version__ {found!r}, the tag {version!r}.")
    readme = (root / "README.md").read_text(encoding="utf-8")
    if f"version {version}" not in readme.lower():
        problems.append(f"The citation in README.md does not name version {version}.")
    if changelog_section(version, root) is None:
        problems.append(f"CHANGELOG.md has no section '## {version} - DATE'.")
    return version, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tag", help="the release tag, for example v1.3.0")
    parser.add_argument("--notes", type=Path, help="write the release notes to this file")
    parser.add_argument("--repository", default="wpolitarczyk/gaknot",
                        help="OWNER/NAME on GitHub, for links in the notes")
    args = parser.parse_args(argv)
    version, problems = check(args.tag)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    if args.notes is not None:
        notes = absolute_links(changelog_section(version), args.repository, args.tag)
        args.notes.write_text(notes, encoding="utf-8")
    print(f"Release {args.tag}: version {version} is consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
