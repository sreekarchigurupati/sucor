"""Builds the compiled kernels (sucor_kernels.pyx). Everything else is in pyproject.toml."""
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

# a * b + c is not fused into one rounding, so the float32 results are the same on every CPU
# and compiler
flags = ["/O2", "/fp:precise"] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]

setup(ext_modules=cythonize(
    [Extension("sucor_kernels", ["sucor_kernels.pyx"], extra_compile_args=flags)],
    language_level=3))
