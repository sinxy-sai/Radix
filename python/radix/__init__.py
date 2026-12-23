"""Modular C++20 numerical kernels with NumPy-compatible inputs."""

from ._core import __version__
from . import elementary, linalg, signal

__all__ = ["__version__", "elementary", "linalg", "signal"]
