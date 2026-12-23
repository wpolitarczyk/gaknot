"""Remove generated execution state from every project notebook.

Notebook outputs are convenient while experimenting, but they quickly become
stale and make source reviews noisy. This script preserves cell sources and
durable descriptive metadata while removing code-cell results, execution
counts, execution-specific cell metadata, and cached widget state.

It also undoes the incidental changes Jupyter makes on every save, so that
saving a notebook without editing it leaves no diff: cell sources stored as
lists of lines are joined into one string, the SageMath kernelspec records
the language ``sage``, and ``language_info.version`` keeps only the major and
minor Python version.

The implementation uses only Python's standard library so ``make
prep_commit`` remains a cleanup command that does not require SageMath or the
optional notebook dependencies to be importable by the active Python.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TRANSIENT_CELL_METADATA = frozenset({
    "ExecuteTime",
    "execution",
    "trusted",
})
SAGE_KERNEL_NAME = "sagemath"
SAGE_KERNEL_LANGUAGE = "sage"


def normalize_cell_source(cell: dict) -> bool:
    """Join a source stored as a list of lines; return whether it changed."""

    source = cell.get("source")
    if isinstance(source, list):
        cell["source"] = "".join(source)
        return True
    return False


def normalize_notebook_metadata(metadata: dict) -> bool:
    """Make the kernelspec and Python version independent of the local Jupyter.

    Only fields that are already present are touched, so a notebook without
    a kernelspec or ``language_info`` is left alone.
    """

    changed = False
    kernelspec = metadata.get("kernelspec")
    if (
        isinstance(kernelspec, dict)
        and kernelspec.get("name") == SAGE_KERNEL_NAME
        and "language" in kernelspec
        and kernelspec["language"] != SAGE_KERNEL_LANGUAGE
    ):
        kernelspec["language"] = SAGE_KERNEL_LANGUAGE
        changed = True

    language_info = metadata.get("language_info")
    if isinstance(language_info, dict):
        version = language_info.get("version")
        if isinstance(version, str):
            short = ".".join(version.split(".")[:2])
            if short != version:
                language_info["version"] = short
                changed = True
    return changed


def notebook_paths(targets: list[str]) -> list[Path]:
    """Resolve files and directories to non-checkpoint notebooks."""

    requested = [Path(target) for target in targets] or [REPOSITORY_ROOT]
    notebooks: list[Path] = []

    for requested_path in requested:
        path = (
            requested_path
            if requested_path.is_absolute()
            else REPOSITORY_ROOT / requested_path
        )
        if path.is_dir():
            candidates = path.rglob("*.ipynb")
            notebooks.extend(
                candidate
                for candidate in candidates
                if ".ipynb_checkpoints" not in candidate.parts
                and ".git" not in candidate.parts
            )
        elif path.suffix == ".ipynb" and path.is_file():
            if ".ipynb_checkpoints" not in path.parts:
                notebooks.append(path)
        else:
            raise FileNotFoundError(f"notebook target does not exist: {path}")

    # A caller may name the same file directly and through a directory.
    return sorted(dict.fromkeys(path.resolve() for path in notebooks))


def clean_notebook(path: Path) -> bool:
    """Strip generated execution state and return whether the file changed."""

    with path.open(encoding="utf-8") as notebook_file:
        notebook = json.load(notebook_file)

    changed = False
    for cell in notebook.get("cells", []):
        changed |= normalize_cell_source(cell)
        if cell.get("cell_type") != "code":
            continue

        if cell.get("outputs") != []:
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None or "execution_count" not in cell:
            cell["execution_count"] = None
            changed = True

        metadata = cell.get("metadata")
        if isinstance(metadata, dict):
            for key in TRANSIENT_CELL_METADATA:
                if key in metadata:
                    del metadata[key]
                    changed = True

    # Jupyter stores widget output state at notebook level rather than in one
    # cell. It is generated display data and must disappear with the outputs
    # that refer to it.
    notebook_metadata = notebook.get("metadata")
    if isinstance(notebook_metadata, dict) and "widgets" in notebook_metadata:
        del notebook_metadata["widgets"]
        changed = True
    if isinstance(notebook_metadata, dict):
        changed |= normalize_notebook_metadata(notebook_metadata)

    if changed:
        serialized = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".cleaning",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(serialized)
            shutil.copymode(path, tmp_path)
            tmp_path.replace(path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove outputs and execution state from Jupyter notebooks."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Notebook files or directories (default: the whole repository).",
    )
    arguments = parser.parse_args()

    paths = notebook_paths(arguments.targets)
    changed_paths = [path for path in paths if clean_notebook(path)]

    for path in changed_paths:
        try:
            display_path = path.relative_to(REPOSITORY_ROOT)
        except ValueError:
            display_path = path
        print(f"Cleaned notebook execution state: {display_path}")

    print(
        f"Notebook cleanup complete: {len(changed_paths)} changed, "
        f"{len(paths) - len(changed_paths)} already clean."
    )


if __name__ == "__main__":
    main()
