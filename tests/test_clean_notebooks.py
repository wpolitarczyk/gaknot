"""Tests for the pre-commit Jupyter notebook sanitizer.

These tests use a temporary notebook rather than any mathematical tutorial.
That makes it possible to verify removal of every generated field without
ever committing deliberately stale output to the real notebooks.
"""

import json
import pytest

from scripts.clean_notebooks import clean_notebook, notebook_paths
from scripts.execute_notebooks import notebook_paths as execute_notebook_paths


def test_clean_notebook_removes_execution_state_but_preserves_sources(tmp_path):
    """Code, Markdown, and durable metadata survive while results disappear."""

    notebook_path = tmp_path / "example.ipynb"
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"purpose": "explanation"},
                "source": "# Mathematical explanation",
            },
            {
                "cell_type": "code",
                "execution_count": 7,
                "metadata": {
                    "ExecuteTime": {"start_time": "generated"},
                    "execution": {"iopub.status.busy": "generated"},
                    "trusted": True,
                    "tags": ["keep-this-tag"],
                },
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": "stale output\n",
                    }
                ],
                "source": "answer = 6 * 7",
            },
        ],
        "metadata": {
            "kernelspec": {"name": "sagemath"},
            "widgets": {"application/vnd.jupyter.widget-state+json": {}},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")

    assert clean_notebook(notebook_path)

    cleaned = json.loads(notebook_path.read_text(encoding="utf-8"))
    markdown_cell, code_cell = cleaned["cells"]
    assert markdown_cell == notebook["cells"][0]
    assert code_cell["source"] == "answer = 6 * 7"
    assert code_cell["outputs"] == []
    assert code_cell["execution_count"] is None
    assert code_cell["metadata"] == {"tags": ["keep-this-tag"]}
    assert cleaned["metadata"] == {"kernelspec": {"name": "sagemath"}}


def test_clean_notebook_does_not_rewrite_an_already_clean_file(tmp_path):
    """A clean notebook remains byte-for-byte stable across repeated cleanup."""

    notebook_path = tmp_path / "clean.ipynb"
    original = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": "value = 1",
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
        },
        separators=(",", ":"),
    )
    notebook_path.write_text(original, encoding="utf-8")

    assert not clean_notebook(notebook_path)
    assert notebook_path.read_text(encoding="utf-8") == original


def test_clean_notebook_normalizes_missing_keys_and_preserves_unicode(tmp_path):
    """Missing execution_count/outputs are normalized and Unicode survives."""
    notebook_path = tmp_path / "unicode.ipynb"
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "metadata": {"trusted": True},
                "source": "# Δ(t) — Zażółć gęślą jaźń",
            }
        ],
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")

    assert clean_notebook(notebook_path)
    cleaned = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell = cleaned["cells"][0]
    assert cell["outputs"] == []
    assert cell["execution_count"] is None
    assert cell["metadata"] == {}
    assert "Δ(t) — Zażółć gęślą jaźń" in cell["source"]
    assert not clean_notebook(notebook_path)
    assert list(tmp_path.glob(".*.cleaning")) == []


def test_notebook_paths_filtering_and_errors(tmp_path):
    """Both scripts exclude .ipynb_checkpoints and reject missing targets."""
    kept = tmp_path / "sub" / "tutorial.ipynb"
    ckpt = tmp_path / "sub" / ".ipynb_checkpoints" / "tutorial-checkpoint.ipynb"
    kept.parent.mkdir(parents=True)
    ckpt.parent.mkdir(parents=True)
    kept.write_text("{}", encoding="utf-8")
    ckpt.write_text("{}", encoding="utf-8")

    found_clean = notebook_paths([str(tmp_path), str(kept)])
    found_exec = execute_notebook_paths([str(tmp_path), str(kept)])
    assert found_clean == [kept.resolve()]
    assert found_exec == [kept.resolve()]

    with pytest.raises(FileNotFoundError):
        notebook_paths([str(tmp_path / "missing.ipynb")])
    with pytest.raises(FileNotFoundError):
        execute_notebook_paths([str(tmp_path / "missing.ipynb")])


def test_clean_notebook_undoes_incidental_jupyter_save_changes(tmp_path):
    """Line-list sources, the kernel language and the patch version normalize."""
    notebook_path = tmp_path / "saved.ipynb"
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Title\n", "\n", "Text."]},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"jupyter": {"source_hidden": True}, "tags": ["hide-cell"]},
                "outputs": [],
                "source": ["x = 1\n", "y = 2"],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "SageMath 10.7", "language": "python", "name": "sagemath"},
            "language_info": {"name": "python", "version": "3.11.15"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")

    assert clean_notebook(notebook_path)
    cleaned = json.loads(notebook_path.read_text(encoding="utf-8"))
    markdown_cell, code_cell = cleaned["cells"]
    assert markdown_cell["source"] == "# Title\n\nText."
    assert code_cell["source"] == "x = 1\ny = 2"
    assert code_cell["metadata"] == {"jupyter": {"source_hidden": True}, "tags": ["hide-cell"]}
    assert cleaned["metadata"]["kernelspec"]["language"] == "sage"
    assert cleaned["metadata"]["language_info"]["version"] == "3.11"
    assert not clean_notebook(notebook_path)


def test_clean_notebook_leaves_other_kernels_alone(tmp_path):
    """Only the SageMath kernelspec is rewritten."""
    notebook_path = tmp_path / "python.ipynb"
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")
    assert not clean_notebook(notebook_path)


def test_committed_notebooks_are_clean():
    """Every tutorial notebook is already in the normalized committed form."""
    from pathlib import Path
    import shutil
    import tempfile

    notebooks = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
    assert notebooks
    with tempfile.TemporaryDirectory() as directory:
        for path in notebooks:
            copy = Path(directory) / path.name
            shutil.copyfile(path, copy)
            assert not clean_notebook(copy), f"{path.name} needs make clean_notebooks"
