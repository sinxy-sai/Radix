"""Typed, deferred tensor graphs with explicit rounding and storage boundaries."""
from functools import wraps
import numpy as np
from . import core
from ._core import core as _native

OPS = _native.operation_info()
REDUCTIONS = ("sum", "mean", "prod", "min", "max", "norm", "all", "any")
PRODUCTS = ("dot", "vdot", "matvec", "matmul")
FRONTENDS = _native.frontends()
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
    __slots__ = ("op", "args", "dtype", "compute", "shape", "_metadata", "operands", "axes", "keepdims")

    def __init__(self, op, *args, dtype=None, complex_domain=False, real_only=False, axes=None, keepdims=False):
        self.op, self.axes, self.keepdims = op, axes, bool(keepdims)
        self.args = tuple(map(operand, args))
        self._metadata = tuple((a.shape, a.dtype) for a in self.args)
        types = tuple(a.dtype for a in self.args)
        if not types or any(t.kind not in "biufc" for t in types):
            raise TypeError("expected numeric input")
        if real_only and any(t.kind == "c" for t in types):
            raise TypeError("expected real inputs")
        if op in REDUCTIONS + PRODUCTS:
            if len(args) != (2 if op in PRODUCTS else 1):
                raise ValueError("incorrect number of operands")
            if op in ("all", "any"):
                if types[0].kind != "b":
                    raise TypeError("expected boolean mask")
                self.compute = types[0]
            else:
                self.compute = core._result_type((np.dtype("c8"), *types) if complex_domain else types)
                if op in ("min", "max", "matvec") and self.compute.kind == "c":
                    raise TypeError("expected real inputs")
            self.operands = (self.compute,) * len(types)
            self.shape, self.dtype = _native.collective_shape(
                op, self.args[0].shape, self.args[1].shape if len(args) == 2 else (),
                self.axes, self.keepdims, self.compute)
            return
        self.shape = core._broadcast_shape(tuple(a.shape for a in self.args))
        if op in (None, "cast"):
            if len(args) != 1:
                raise ValueError("expected one input")
            self.compute = self.dtype = np.dtype(dtype) if op else types[0]
            self.operands = types
            return
        if op not in OPS:
            raise ValueError(f"unknown operation {op}")
        self.compute, self.dtype, self.operands = _native.resolve(op, types, complex_domain)

    def __bool__(self):
        if self.op in ("any", "all") and self.shape == ():
            return bool(self.numpy()[()])
        return super().__bool__()

    def numpy(self):
        from . import gpu
        result = self.eval()
        return result.numpy() if isinstance(result, gpu.Array) else np.asarray(result, dtype=self.dtype)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("a deferred result requires evaluation")
        return np.asarray(self.numpy(), dtype=dtype)

    def sum(self, axis=None, **kwargs):
        from .tensor import sum
        return sum(self, axis, **kwargs)

    def mean(self, axis=None, **kwargs):
        from .tensor import mean
        return mean(self, axis, **kwargs)

    def prod(self, axis=None, **kwargs):
        from .tensor import prod
        return prod(self, axis, **kwargs)

    def min(self, axis=None, **kwargs):
        from .tensor import min
        return min(self, axis, **kwargs)

    def max(self, axis=None, **kwargs):
        from .tensor import max
        return max(self, axis, **kwargs)

    def norm(self, axis=None, **kwargs):
        from .tensor import norm
        return norm(self, axis, **kwargs)

    def all(self, axis=None, **kwargs):
        from .tensor import all
        return all(self, axis, **kwargs)

    def any(self, axis=None, **kwargs):
        from .tensor import any
        return any(self, axis, **kwargs)


def lazy(x):
    return x if isinstance(x, Expression) else Expression(None, x)


def _validate_node(value):
    if value._metadata != tuple((a.shape, a.dtype) for a in value.args):
        raise core.ShapeError("borrowed input shape or dtype changed")


def _lower(roots, selected, *, explicit=None):
    """Iterative postorder lowering shared by planning and both executors."""
    from . import gpu
    inputs, types, steps, seen = [], [], [], {}

    def append(op, compute, regs, axes=None, keep=False):
        steps.append((op, compute, regs + [regs[0]]*(3-len(regs)), axes, keep))
        return -len(steps)

    def key(value, required):
        return id(value), required

    stack = [(root, root.dtype, False) for root in reversed(roots)]
    while stack:
        value, required, ready = stack.pop()
        token = key(value, required)
        if token in seen:
            continue
        if isinstance(value, Expression):
            _validate_node(value)
            if value.op is None:
                child = value.args[0]
                if ready:
                    seen[token] = seen[key(child, required)]
                else:
                    stack.extend(((value, required, True), (child, required, False)))
                continue
            if value.dtype not in gpu._STORAGE:
                # Non-register storage (e.g. int64) is allowed at a host boundary.
                if selected >= 0:
                    raise TypeError("unsupported GPU storage type")
                raise TypeError("unsupported intermediate storage for execution plan")
            elif required != value.dtype:
                if ready:
                    seen[token] = append("cast", required, [seen[key(value, value.dtype)]])
                else:
                    stack.extend(((value, required, True), (value, value.dtype, False)))
                continue
            else:
                operands = value.operands
                if value.op == "cast" and operands[0] not in gpu._STORAGE:
                    # Unsupported host storage is converted at the boundary.
                    # An explicit integer cast must not saturate like ldexp.
                    child = value.args[0]
                    if isinstance(child, Expression) and child.op is None:
                        _validate_node(child)
                        child = child.args[0]
                    if explicit is not None:
                        explicit.add(len(inputs))
                    seen[token] = append("cast", required, [len(inputs)])
                    inputs.append(child)
                    types.append(required)
                    continue
                children = tuple(zip(value.args, operands))
                if ready:
                    regs = [seen[key(a, dt)] for a, dt in children]
                    seen[token] = append(value.op, value.compute, regs, value.axes, value.keepdims)
                else:
                    stack.append((value, required, True))
                    stack.extend((a, dt, False) for a, dt in reversed(children))
                continue
        # Canonicalize register-backed leaves before promotion. Otherwise
        # one host array can occupy two input slots, and the plan cannot be
        # rebound to an equivalent resident view with the original dtype.
        if value.dtype in gpu._STORAGE and value.dtype != required:
            if ready:
                seen[token] = append("cast", required, [seen[key(value, value.dtype)]])
            else:
                stack.extend(((value, required, True), (value, value.dtype, False)))
            continue
        seen[token] = len(inputs)
        inputs.append(value)
        types.append(required)

    def register(i):
        return i if i >= 0 else len(inputs)-i-1

    code = [(op, dt, *map(register, regs), axes, keep) for op, dt, regs, axes, keep in steps]
    outputs = [register(seen[key(x, x.dtype)]) for x in roots]
    return inputs, _native.TypedProgram(types, code, outputs)


def _check_host_aliases(inputs, outputs, program):
    if len(outputs) != 1 or outputs[0] is None:
        return
    dst = outputs[0]
    for src, dtype in zip(inputs, program.types):
        # Planning sees the original inputs. Alignment and dtype conversions
        # create independent storage before the executor checks for aliases.
        if not isinstance(src, np.ndarray) or src.dtype != dtype or not src.flags.aligned:
            continue
        if np.shares_memory(src, dst) and not (
                src.ctypes.data == dst.ctypes.data and src.shape == dst.shape and
                src.strides == dst.strides and src.dtype == dst.dtype):
            raise core.ShapeError("overlapping array views")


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


def _overlaps(a, b):
    from . import gpu
    if isinstance(a, gpu.Array) and isinstance(b, gpu.Array):
        return a._native_view.overlaps(b._native_view)
    return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.shares_memory(a, b)


def evaluate(expr, *, out=None, device=None):
    """Evaluate single or multiple output graphs, validating destinations first."""
    if isinstance(expr, tuple):
        from . import gpu
        outputs = (None,)*len(expr) if out is None else out
        if not isinstance(outputs, tuple) or len(outputs) != len(expr):
            raise TypeError("expected one output per result")
        if expr and all(isinstance(x, (Expression, gpu.Array, np.ndarray)) and x.dtype in gpu._STORAGE
                        for x in expr):
            from ._planning import plan
            return plan(expr, device=device, out=outputs).execute()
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
                if _overlaps(dst, prev):
                    raise core.ShapeError("overlapping tuple outputs")
        # Evaluate all regions before writing an output that may alias an input.
        values = [_evaluate(x, None, device, dst is not None) for x, dst in zip(expr, outputs)]
        # A leaf or no-op cast may return borrowed storage. Snapshot it before
        # another destination overwrites it, including results without an out.
        for i, value in enumerate(values):
            if any(j != i and _overlaps(value, dst) for j, dst in enumerate(outputs)):
                values[i] = value.copy()
        return tuple(core._write(v, dst) for v, dst in zip(values, outputs))
    return _evaluate(expr, out, device, False)


def _evaluate(expr, out, device, keep_on_device):
    from . import gpu
    root = expr if isinstance(expr, gpu.Array) else lazy(expr)
    if isinstance(root, Expression) and root.op is not None and root.dtype in gpu._STORAGE:
        from ._planning import plan
        return plan(root, device=device, out=out)._run(keep_on_device)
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
    _validate_node(root)
    child = root.args[0]
    if isinstance(child, Expression) and child.op is None:
        _validate_node(child)
        child = child.args[0]
    if isinstance(child, Expression):
        child = _evaluate(child, None, device if selected < 0 else f"gpu:{selected}", True)
    if root.op == "cast":
        if child.dtype == root.dtype:
            child = child.copy()
        elif not isinstance(child, gpu.Array):
            child = child.astype(root.dtype)
    if selected >= 0:
        result = gpu._coerce(child, selected, root.dtype)
        if resident or keep_on_device or isinstance(out, gpu.Array):
            return core._write(result, out)
        result = result.numpy()
    else:
        result = np.require(child, dtype=root.dtype, requirements=["A"])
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
