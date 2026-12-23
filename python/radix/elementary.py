"""Elementwise real functions."""

from typing import overload

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import RealArray, real
from ._core import elementary as _native


@overload
def sqrt(x: float) -> float: ...


@overload
def sqrt(x: ArrayLike) -> RealArray | float: ...


def sqrt(x: ArrayLike) -> RealArray | float:
    """Square root of a real scalar or array. Negative arguments yield NaN."""
    if type(x) in (float, int, bool):
        return _native.sqrt(float(x))
    a = real(x)
    if a.ndim == 0:
        return float(_native.sqrt_array(a.reshape(1))[0])
    return _native.sqrt_array(a)
