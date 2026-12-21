"""Generate the active Sage modules before setuptools collects Python files."""

import os
import subprocess

from setuptools import setup
from setuptools.command.build_py import build_py


class SageBuildPy(build_py):
    def run(self):
        # Pip's isolated sitecustomize removes the external Sage installation
        # from sys.path. Let the Sage executable use its own Python environment.
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        subprocess.run(["make", "build"], check=True, env=env)
        super().run()


setup(cmdclass={"build_py": SageBuildPy})
