"""Deferred typed expressions. Evaluation executes a graph with live input references."""
from functools import wraps

import numpy as np

from . import core
from ._core import core as _native


class Operators:
    __array_priority__ = 1000

    def __add__(self, other):
        return Expression("add", self, other)

    def __radd__(self, other):
        return Expression("add", other, self)

    def __sub__(self, other):
        return Expression("subtract", self, other)

    def __rsub__(self, other):
        return Expression("subtract", other, self)

    def __mul__(self, other):
        return Expression("multiply", self, other)

    def __rmul__(self, other):
        return Expression("multiply", other, self)

    def __truediv__(self, other):
        return Expression("divide", self, other)

    def __rtruediv__(self, other):
        return Expression("divide", other, self)

    def __pow__(self, other):
        return Expression("pow", self, other)

    def __rpow__(self, other):
        return Expression("pow", other, self)

    def __matmul__(self, other):
        from .tensor import matmul
        return matmul(self, other)

    def __rmatmul__(self, other):
        from .tensor import matmul
        return matmul(other, self)

    def __neg__(self):
        return Expression("negate", self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.matmul:
            from .tensor import matmul
            return matmul(*inputs)
        op = {"negative": "negate", "conjugate": "conj", "power": "pow", "arcsin": "asin",
              "arccos": "acos", "arctan": "atan", "arctan2": "atan2"}.get(ufunc.__name__, ufunc.__name__)
        if op not in ("add", "subtract", "multiply", "divide", "negate", "sqrt", "exp", "log", "sin", "cos", "conj",
                      "exp2", "expm1", "log2", "log10", "log1p", "tan", "asin", "acos", "atan", "pow", "atan2"):
            return NotImplemented
        return Expression(op, *inputs)

    def eval(self, *, out=None, device=None):
        return evaluate(self, out=out, device=device)


class Expression(Operators):
    """An operation and its input references. Leaves remain live until evaluation."""
    __slots__ = ("op", "args", "dtype", "shape")

    def __init__(self, op, *args):
        self.op = op
        self.args = tuple(a if isinstance(a, Operators) else np.asarray(a) for a in args)
        self.dtype = core._result_type(tuple(a.dtype for a in self.args))
        self.shape = core._broadcast_shape(tuple(a.shape for a in self.args))


def lazy(x):
    """Borrow an input and defer elementwise arithmetic until eval()."""
    return x if isinstance(x, Operators) else Expression(None, x)


def _lower(root, device):
    # Each node is emitted once. A precision transition is a rounding
    # boundary: finish the lower-precision subtree before widening it.
    inputs, steps, seen = [], [], {}

    def emit(value):
        key = id(value)
        if key in seen:
            return seen[key]
        if isinstance(value, Expression) and value.op is None:
            index = emit(value.args[0])
        elif isinstance(value, Expression) and value.dtype == root.dtype:
            a = emit(value.args[0])
            b = emit(value.args[1]) if len(value.args) == 2 else a
            steps.append((value.op, a, b))
            index = -len(steps)
        else:
            if isinstance(value, Expression):
                value = evaluate(value, device=device)
            inputs.append(value)
            index = len(inputs) - 1
        seen[key] = index
        return index

    emit(root)
    n = len(inputs)

    def register(i):
        return i if i >= 0 else n - i - 1

    return inputs, [(op, register(a), register(b)) for op, a, b in steps]


def _resident(value):
    from .gpu import Array
    if isinstance(value, Expression):
        return any(_resident(v) for v in value.args)
    return isinstance(value, Array)


def _apply(expr, *, out, device):
    # Keep an explicitly lazy input inside the surrounding fused graph.
    if out is None and device is None and any(isinstance(a, Expression) for a in expr.args):
        return expr
    return evaluate(expr, out=out, device=device)


def evaluate(expr, *, out=None, device=None):
    """Evaluate a fused arithmetic graph, returning a host or resident result."""
    return _evaluate(expr, out, device, keep_on_device=False)


def _evaluate(expr, out, device, keep_on_device):
    from . import gpu
    root = lazy(expr)
    selected = core._device(device)
    if isinstance(root, gpu.Array):
        if device == "cpu" or (selected >= 0 and selected != root.device):
            raise ValueError("resident input on a different device")
        return root if out is None else core._write(root.numpy(), out)
    inputs, steps = _lower(root, device)
    resident = {a.device for a in inputs if isinstance(a, gpu.Array)}
    if len(resident) > 1:
        raise ValueError("a graph cannot mix GPU devices")
    if resident:
        actual = next(iter(resident))
        if (selected >= 0 and selected != actual) or device == "cpu":
            raise ValueError("resident input on a different device")
        selected = actual
    if out is not None:
        core._validate_out(out, root.shape, root.dtype)
    if selected >= 0:
        values = [gpu.asarray(x, device=selected, dtype=root.dtype) for x in inputs]
        result = gpu.Array(_native.gpu_eval([a._handle for a in values], steps)) if steps else values[0]
        if (resident or keep_on_device) and out is None:
            return result
        return core._write(result.numpy(), out)
    arrays = tuple(x if x.dtype == root.dtype and x.flags.aligned else
                   np.require(x, dtype=root.dtype, requirements=["A"]) for x in inputs)
    if not steps:
        return core._write(arrays[0], out)
    return _native.evaluate(arrays, steps, out)


def fuse(fn):
    """Trace arithmetic on borrowed arguments and evaluate it in a single traversal."""
    @wraps(fn)
    def fused(*args, out=None, device=None, **kwargs):
        expression = fn(*(lazy(a) for a in args), **{k: lazy(v) for k, v in kwargs.items()})
        return evaluate(expression, out=out, device=device)
    return fused
