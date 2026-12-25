"""Complex arrays, elementary functions and compensated linear algebra."""

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Expression, evaluate


def _inputs(*values):
    arrays = tuple(np.asarray(x) for x in values)
    dtype = core.result_type(np.complex64, *(a.dtype for a in arrays))
    return tuple(np.require(x, dtype=dtype, requirements=["A"]) for x in arrays)


def _elementwise(name, *args, out=None):
    return evaluate(Expression(name, *_inputs(*args)), out=out, device="cpu")


def add(x, y, *, out=None):
    return _elementwise("add", x, y, out=out)


def subtract(x, y, *, out=None):
    return _elementwise("subtract", x, y, out=out)


def multiply(x, y, *, out=None):
    return _elementwise("multiply", x, y, out=out)


def divide(x, y, *, out=None):
    return _elementwise("divide", x, y, out=out)


def conj(x, *, out=None):
    return _elementwise("conj", x, out=out)


def abs(x):
    return _native.complex_component(_inputs(x)[0], False)


def angle(x):
    return _native.complex_component(_inputs(x)[0], True)


def sqrt(x):
    return _elementwise("sqrt", x)


def exp(x):
    return _elementwise("exp", x)


def log(x):
    return _elementwise("log", x)


def sin(x):
    return _elementwise("sin", x)


def cos(x):
    return _elementwise("cos", x)


def dot(x, y):
    return _native.complex_dot(*(np.ascontiguousarray(a) for a in _inputs(x, y)), False)


def vdot(x, y):
    return _native.complex_dot(*(a.ravel() for a in _inputs(x, y)), True)


def matmul(x, y):
    return _native.complex_matmul(*_inputs(x, y))
