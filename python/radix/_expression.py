"""Typed, deferred elementwise graphs with explicit rounding and storage boundaries."""
from functools import wraps
import numpy as np
from . import core
from ._core import core as _native

OPS = _native.operation_info()
ALIASES = dict(negative="negate", absolute="abs", fabs="abs", conjugate="conj",
               power="pow", arcsin="asin", arccos="acos", arctan="atan",
               arctan2="atan2", arcsinh="asinh", arccosh="acosh", arctanh="atanh",
               invert="logical_not", bitwise_and="logical_and", bitwise_or="logical_or",
               bitwise_xor="logical_xor", true_divide="divide")
MULTI = {"frexp": ("mantissa", "exponent"), "modf": ("fractional", "integral"),
         "sincos": ("sin", "cos"), "divmod": ("floor_divide", "remainder")}


class Operators:
    __array_priority__ = 1000

    def __bool__(self):
        raise TypeError("array truth is ambiguous, use any() or all()")

    def __add__(self, other): return Expression("add", self, other)
    def __radd__(self, other): return Expression("add", other, self)
    def __sub__(self, other): return Expression("subtract", self, other)
    def __rsub__(self, other): return Expression("subtract", other, self)
    def __mul__(self, other): return Expression("multiply", self, other)
    def __rmul__(self, other): return Expression("multiply", other, self)
    def __truediv__(self, other): return Expression("divide", self, other)
    def __rtruediv__(self, other): return Expression("divide", other, self)
    def __floordiv__(self, other): return Expression("floor_divide", self, other)
    def __rfloordiv__(self, other): return Expression("floor_divide", other, self)
    def __mod__(self, other): return Expression("remainder", self, other)
    def __rmod__(self, other): return Expression("remainder", other, self)
    def __pow__(self, other): return Expression("pow", self, other)
    def __rpow__(self, other): return Expression("pow", other, self)
    def __and__(self, other): return Expression("logical_and", self, other)
    def __rand__(self, other): return Expression("logical_and", other, self)
    def __or__(self, other): return Expression("logical_or", self, other)
    def __ror__(self, other): return Expression("logical_or", other, self)
    def __xor__(self, other): return Expression("logical_xor", self, other)
    def __rxor__(self, other): return Expression("logical_xor", other, self)
    def __eq__(self, other): return Expression("equal", self, other)
    def __ne__(self, other): return Expression("not_equal", self, other)
    def __gt__(self, other): return Expression("greater", self, other)
    def __ge__(self, other): return Expression("greater_equal", self, other)
    def __lt__(self, other): return Expression("less", self, other)
    def __le__(self, other): return Expression("less_equal", self, other)
    def __invert__(self): return Expression("logical_not", self)
    def __neg__(self): return Expression("negate", self)
    def __abs__(self): return Expression("magnitude" if self.dtype.kind == "c" else "abs", self)
    def __matmul__(self, other):
        from .tensor import matmul
        return matmul(self, other)

    def __rmatmul__(self, other):
        from .tensor import matmul
        return matmul(other, self)

    def __array_function__(self, func, types, args, kwargs):
        if func is np.where and len(args)==3 and not kwargs:
            return Expression("where", *args)
        if func is np.clip and len(args)==3 and not kwargs:
            return Expression("clip", *args)
        if func in (np.real, np.imag, np.angle) and not kwargs:
            return Expression(func.__name__, args[0], complex_domain=True)
        if func is np.shape:
            return self.shape
        return NotImplemented

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or set(kwargs) - {"out"}:
            return NotImplemented
        out = kwargs.get("out")
        if ufunc is np.matmul:
            from .tensor import matmul
            return matmul(*inputs, out=None if out is None else out[0])
        op = ALIASES.get(ufunc.__name__, ufunc.__name__)
        if op == "abs" and self.dtype.kind == "c":
            op = "magnitude"
        if op in MULTI:
            expr = tuple(Expression(name, *inputs) for name in MULTI[op])
        elif op in OPS:
            expr = Expression(op, *inputs)
            out = None if out is None else out[0]
        else:
            return NotImplemented
        return expr if out is None else evaluate(expr, out=out)

    def eval(self, *, out=None, device=None):
        return evaluate(self, out=out, device=device)

    def astype(self, dtype, *, casting="safe", copy=True):
        return core.astype(self, dtype, casting=casting, copy=copy)


def operand(x):
    return x if isinstance(x, Operators) else np.asarray(x)


class Expression(Operators):
    """The register precision and public result dtype may differ, e.g. for predicates."""
    __slots__ = ("op", "args", "dtype", "compute", "shape", "_metadata")

    def __init__(self, op, *args, dtype=None, complex_domain=False, real_only=False):
        self.op = op
        self.args = tuple(map(operand, args))
        self._metadata = tuple((a.shape, a.dtype) for a in self.args)
        types = tuple(a.dtype for a in self.args)
        if not types or any(t.kind not in "biufc" for t in types):
            raise TypeError("expected numeric input")
        if real_only and any(t.kind == "c" for t in types):
            raise TypeError("expected real inputs")
        self.shape = core._broadcast_shape(tuple(a.shape for a in self.args))
        if op in (None, "cast"):
            if len(args) != 1:
                raise ValueError("expected one input")
            self.compute = self.dtype = np.dtype(dtype) if op else types[0]
            return
        if op not in OPS:
            raise ValueError(f"unknown operation {op}")
        n, domain, rule = OPS[op]
        if len(args) != n:
            raise TypeError(f"{op} requires {n} inputs")
        if rule == "select":
            if types[0].kind != "b":
                raise TypeError("where requires a boolean mask")
            types = types[1:]
        if rule == "scale":
            if types[1].kind not in "iu":
                raise TypeError("ldexp requires an integer exponent")
            types = types[:1]
        if rule == "logical" and any(t.kind != "b" for t in types):
            raise TypeError("logical operations require boolean masks")
        if complex_domain:
            types = (np.dtype("c8"), *types)
        comp = core._result_type(types)
        mask = all(t.kind == "b" for t in types)
        if rule == "logical" or mask and (rule == "select" or rule == "predicate"):
            comp = np.dtype("f4")
        if (comp.kind == "c" and domain == "real") or (comp.kind != "c" and domain == "complex"):
            raise TypeError(f"{op} requires {domain} inputs")
        self.compute = self.dtype = comp
        if rule in ("predicate", "logical") or rule == "select" and mask:
            self.dtype = np.dtype(bool)
        elif rule == "component":
            self.dtype = np.dtype("f4" if comp.itemsize == 8 else "f8")
        elif rule == "exponent":
            self.dtype = np.dtype("i4")


def lazy(x):
    return x if isinstance(x, Expression) else Expression(None, x)


def _lower(root, device):
    # A cast, mask, component extraction or precision change ends the current
    # homogeneous register block. Evaluate those children on the same device.
    inputs, steps, seen = [], [], {}

    def emit(value):
        key = id(value)
        if key in seen:
            return seen[key]
        if isinstance(value, Expression):
            if value._metadata != tuple((a.shape, a.dtype) for a in value.args):
                raise core.ShapeError("borrowed input shape or dtype changed")
        if isinstance(value, Expression) and value.op is None:
            index = emit(value.args[0])
        elif (isinstance(value, Expression) and value.op != "cast" and
              (value is root or value.dtype == value.compute == root.compute)):
            regs = [emit(a) for a in value.args]
            steps.append((value.op, *(regs + [regs[0]]*(3-len(regs)))))
            index = -len(steps)
        else:
            if isinstance(value, Expression):
                value = _evaluate(value, None, device, True)
            inputs.append(value)
            index = len(inputs) - 1
        seen[key] = index
        return index

    emit(root)
    n = len(inputs)
    return inputs, [(op, *(i if i >= 0 else n-i-1 for i in regs)) for op, *regs in steps]


def _devices(value):
    from .gpu import Array
    found, seen, stack = set(), set(), [value]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Expression):
            stack.extend(node.args)
        elif isinstance(node, Array):
            found.add(node.device)
    return found


def _resident(value):
    return bool(_devices(value))


def _apply(expr, *, out, device):
    if out is None and device is None and any(isinstance(a, Expression) for a in expr.args):
        return expr
    return evaluate(expr, out=out, device=device)


def _real(op, *args, out=None, device=None):
    return _apply(Expression(op, *args, real_only=True), out=out, device=device)


def function(name, *, complex_domain=False, real_only=False):
    """Build a public entry from the same schema used for native validation."""
    def call(*args, out=None, device=None):
        def node(op):
            return Expression(op, *args, complex_domain=complex_domain, real_only=real_only)
        if name in MULTI:
            nodes = tuple(map(node, MULTI[name]))
            if out is None and device is None and any(isinstance(a, Expression) for a in args):
                return nodes
            return evaluate(nodes, out=out, device=device)
        return _apply(node(name), out=out, device=device)
    call.__name__ = name
    call.__doc__ = f"Elementwise {name}. Accepts broadcast inputs, out= and device=."
    return call


def evaluate(expr, *, out=None, device=None):
    """Evaluate single or multiple output graphs, validating destinations first."""
    if isinstance(expr, tuple):
        from . import gpu
        outputs = (None,)*len(expr) if out is None else out
        if not isinstance(outputs, tuple) or len(outputs) != len(expr):
            raise TypeError("expected one output per result")
        for x, dst in zip(expr, outputs):
            if dst is not None:
                core._validate_out(dst, x.shape, x.dtype)
        devices = set().union(*(_devices(x) for x in (*expr, *outputs)))
        if len(devices) > 1:
            raise ValueError("outputs must share the input device")
        if devices:
            selected = core._device(device)
            actual = next(iter(devices))
            if device == "cpu" or selected >= 0 and selected != actual:
                raise ValueError("output on a different device")
            device = f"gpu:{actual}"
        for i, dst in enumerate(outputs):
            for prev in outputs[:i]:
                if dst is None or prev is None:
                    continue
                if isinstance(dst, gpu.Array) and isinstance(prev, gpu.Array):
                    overlap = dst._base is prev._base and dst.size and prev.size
                else:
                    overlap = isinstance(dst,np.ndarray) and isinstance(prev,np.ndarray) and np.shares_memory(dst,prev)
                if overlap:
                    raise core.ShapeError("overlapping tuple outputs")
        # Evaluate both before writing an output that may alias an input.
        values = tuple(_evaluate(x, None, device, dst is not None) for x,dst in zip(expr,outputs))
        return tuple(core._write(v, dst) for v, dst in zip(values, outputs))
    return _evaluate(expr, out, device, False)


def _evaluate(expr, out, device, keep_on_device):
    from . import gpu
    root = expr if isinstance(expr, gpu.Array) else lazy(expr)
    selected = core._device(device)
    resident = _devices(root)
    destinations = resident | _devices(out)
    if len(destinations) > 1:
        raise ValueError("a graph cannot mix GPU devices")
    if destinations:
        actual = next(iter(destinations))
        if (selected >= 0 and selected != actual) or device == "cpu":
            raise ValueError("resident input on a different device")
        selected = actual
    if out is not None:
        core._validate_out(out, root.shape, root.dtype)
    if isinstance(root, gpu.Array):
        return core._write(root, out)
    target = f"gpu:{selected}" if selected >= 0 else "cpu"
    if root.op == "cast":
        child = root.args[0]
        if isinstance(child, Expression) and child.op is None:
            # Convert a borrowed host input before upload, even for source
            # types (int64, float16) without resident storage.
            inputs, steps = _lower(child, target)
        else:
            inputs, steps = [_evaluate(child, None, target, True)], []
        # Same-type copy=False is already elided in core.astype. A cast
        # left in the graph must not return a borrowed view to the caller.
        if inputs[0].dtype == root.dtype:
            inputs = [inputs[0].copy()]
        elif selected >= 0 and not isinstance(inputs[0], gpu.Array):
            # The casting policy was checked at construction. Do this
            # explicit host conversion before gpu.asarray's lossless checks.
            inputs = [inputs[0].astype(root.dtype)]
    else:
        inputs, steps = _lower(root, target)
    if selected >= 0:
        values = [gpu._coerce(x, selected, root.compute) for x in inputs]
        result = gpu.Array(_native.gpu_eval([v._handle for v in values], steps)) if steps else values[0]
        if result.dtype != root.dtype:
            result = gpu.Array(_native.gpu_convert(result._handle, root.dtype))
        if resident or keep_on_device or isinstance(out, gpu.Array):
            return core._write(result, out)
        result = result.numpy()
    else:
        arrays = tuple(np.require(x, dtype=root.compute, requirements=["A"]) for x in inputs)
        if steps and out is not None and root.dtype == root.compute:
            return _native.evaluate(arrays, steps, out)
        result = _native.evaluate(arrays, steps, None) if steps else arrays[0]
        if result.dtype != root.dtype:
            result = result.real.astype(root.dtype)
    if result.shape != root.shape:
        raise core.ShapeError("borrowed input shape changed")
    if out is None and not keep_on_device and result.ndim == 0:
        return result.item()
    return core._write(result, out)


def fuse(fn):
    """Trace arithmetic on borrowed arguments and evaluate in one execution scope."""
    @wraps(fn)
    def fused(*args, out=None, device=None, **kwargs):
        expression = fn(*(lazy(a) for a in args), **{k: lazy(v) for k, v in kwargs.items()})
        return evaluate(expression, out=out, device=device)
    return fused
