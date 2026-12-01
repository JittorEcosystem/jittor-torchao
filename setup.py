"""Include the repository's compatibility lock in the installed package."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        source = Path(__file__).with_name("compatibility.json")
        destination = Path(self.build_lib) / "jittor_torchao" / source.name
        self.copy_file(str(source), str(destination))


setup(cmdclass={"build_py": BuildPy})
