"""Build from source without relying on the developer's preparsed files."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def test_clean_wheel_imports_in_isolation(tmp_path):
    """Exercise Sage preparsing during wheel creation from a clean source tree.

    Import directly from the wheel in isolated mode so a checkout or
    an existing installation cannot supply a missing module.
    """
    root = Path(__file__).resolve().parents[1]
    for name in ("Makefile", "README.md", "MANIFEST.in", "pyproject.toml", "setup.py"):
        shutil.copy(root / name, tmp_path)
    src = tmp_path / "src"
    shutil.copytree(root / "src/gaknot", src / "gaknot",
                    ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"))
    for source in src.rglob("*.sage"):
        source.with_suffix(".py").unlink(missing_ok=True)

    # Mimic pip's isolated PYTHONPATH without downloading build dependencies.
    # Leaking this path to the external Sage preparser would hide Sage.
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    (isolated / "sage.py").write_text("raise ImportError('isolated build path')\n")
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-build-isolation",
         "--no-deps", "--no-index", "-w", "wheels"],
        cwd=tmp_path, check=True, env=dict(os.environ, PYTHONPATH=str(isolated)),
    )
    wheel, = (tmp_path / "wheels").glob("gaknot-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert not any(name.startswith("gaknot/legacy/") for name in archive.namelist())
    subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import gaknot; "
         "assert gaknot.__file__.startswith(sys.argv[1]); "
         "assert all(hasattr(gaknot, name) for name in gaknot.__all__)", str(wheel)],
        cwd=tmp_path, check=True,
    )
