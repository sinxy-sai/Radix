"""Typed, deferred elementwise graphs with explicit rounding and storage boundaries."""
from functools import wraps
import numpy as np
from . import core
from ._core import core as _native

OPS = _native.operation_info()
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
    __slots__ = ("op", "args", "dtype", "compute", "shape", "_metadata", "operands")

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
            self.operands = types
            return
        if op not in OPS:
            raise ValueError(f"unknown operation {op}")
        self.compute, self.dtype, self.operands = _native.resolve(op, types, complex_domain)


def lazy(x):
    return x if isinstance(x, Expression) else Expression(None, x)


def _validate_node(value):
    if value._metadata != tuple((a.shape, a.dtype) for a in value.args):
        raise core.ShapeError("borrowed input shape or dtype changed")


def _lower(roots, selected):
    """Lower a DAG into registers. Boundaries retain the child's original precision."""
    from . import gpu
    inputs, steps, seen, materialized = [], [], {}, {}
    device = f"gpu:{selected}" if selected >= 0 else "cpu"

    def append(op, compute, regs):
        steps.append((op, compute, *(regs + [regs[0]]*(3-len(regs)))))
        return -len(steps)

    def emit(value, required):
        key = id(value), required
        if key in seen:
            return seen[key]
        if isinstance(value, Expression):
            _validate_node(value)
            if value.op is None:
                return emit(value.args[0], required)
            if selected < 0:
                # CPU vector kernels take one homogeneous register block.
                inline = value.op != "cast" and (value is roots[0] or
                          value.dtype == value.compute == roots[0].compute == required)
            else:
                # Device precision transitions are scheduled by the native planner.
                inline = value.op != "cast" or value.operands[0] in gpu._STORAGE
            if inline and value.op == "cast" and not isinstance(value.args[0], gpu.Array):
                # Host casts must apply before an unsupported source type reaches the GPU.
                child = value.args[0]
                inline = isinstance(child, Expression) and (child.op is not None or
                                                            isinstance(child.args[0], gpu.Array))
            if inline:
                if required != value.dtype:
                    # Reuse the original register even when another consumer
                    # requests this node at a different precision.
                    reg = append("cast", required, [emit(value, value.dtype)])
                else:
                    regs = [emit(a, dt) for a, dt in zip(value.args, value.operands)]
                    reg = append(value.op, value.compute, regs)
                seen[key] = reg
                return reg
            if id(value) not in materialized:
                materialized[id(value)] = _evaluate(value, None, device, True)
            value = materialized[id(value)]
        if required == np.dtype("i4") and value.dtype != required:
            # Saturate wide exponents before conversion. Wrapping an int64
            # into int32 changes the direction of overflow or underflow.
            lower = 0 if value.dtype.kind == "u" else -4096
            value = np.clip(value, lower, 4096)
        if selected >= 0:
            if isinstance(value, gpu.Array) and value.dtype != required:
                reg = append("cast", required, [emit(value, value.dtype)])
                seen[key] = reg
                return reg
            value = gpu._coerce(value, selected, required)
        else:
            value = np.require(value, dtype=required, requirements=["A"])
        seen[key] = len(inputs)
        inputs.append(value)
        return seen[key]

    outputs = [emit(root, root.dtype) for root in roots]
    def register(i):
        return i if i >= 0 else len(inputs)-i-1
    code = [(op, dt, *map(register, regs)) for op, dt, *regs in steps]
    plan = _native.TypedProgram([x.dtype for x in inputs], code, list(map(register, outputs)))
    return inputs, plan


def _device_graph(roots, outputs, selected, keep):
    from . import gpu
    inputs, plan = _lower(roots, selected)
    targets = [dst if isinstance(dst, gpu.Array) else gpu.empty(x.shape, x.dtype, device=selected)
               for x, dst in zip(roots, outputs)]
    _native.gpu_eval(plan, [v._native_view for v in inputs], [v._native_view for v in targets])

    def result(x, target, dst):
        if isinstance(dst, gpu.Array):
            return dst
        if dst is None and (keep or _resident(x)):
            return target
        host = target.numpy()
        if dst is None and not host.ndim:
            return host.item()
        return core._write(host, dst)
    return tuple(map(result, roots, targets, outputs))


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
        selected = core._device(device)
        if (selected >= 0 and expr and
                all(isinstance(x, Expression) and x.op not in (None, "cast") for x in expr) and
                len({x.shape for x in expr}) == 1):
            return _device_graph(expr, outputs, selected, False)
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
    if root.op in (None, "cast"):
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
    elif selected >= 0:
        return _device_graph((root,), (out,), selected, keep_on_device)[0]
    else:
        inputs, plan = _lower((root,), selected)
        compute = np.dtype("f4") if root.compute.kind == "b" else root.compute
        arrays = tuple(np.require(x, dtype=compute, requirements=["A"]) for x in inputs)
        if out is not None and root.dtype == compute:
            return _native.evaluate(arrays, plan, out)
        result = _native.evaluate(arrays, plan, None)
        result_type = plan.types[plan.outputs[0]]
        if result.dtype != result_type:
            result = result.real.astype(result_type)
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
