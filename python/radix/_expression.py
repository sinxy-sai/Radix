"""Typed, deferred tensor graphs with explicit rounding and storage boundaries."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
from numpy.typing import DTypeLike

import radix as _radix
from . import _types as _sig, core
from ._core import core as _native

_Apply = Callable[[tuple[_sig.Input, ...], _sig.Outputs, _sig.Target], _sig.Applied]
_Entry = Callable[..., _sig.Applied]
_Step = tuple[str, np.dtype, list[int], tuple[int, ...] | None, bool]

OPS = _native.operation_info()
REDUCTIONS = ("sum", "mean", "prod", "min", "max", "norm", "all", "any")
PRODUCTS = ("dot", "vdot", "matvec", "vecmat", "matmul")
FRONTENDS = _native.frontends()
ALIASES = dict(negative="negate", absolute="abs", fabs="abs", conjugate="conj",
               power="pow", arcsin="asin", arccos="acos", arctan="atan",
               arctan2="atan2", arcsinh="asinh", arccosh="acosh", arctanh="atanh",
               invert="logical_not", bitwise_and="logical_and", bitwise_or="logical_or",
               bitwise_xor="logical_xor", true_divide="divide")
MULTI = {"frexp": ("mantissa", "exponent"), "modf": ("fractional", "integral"),
         "sincos": ("sin", "cos"), "divmod": ("floor_divide", "remainder")}


class Operators:
    __slots__ = ("__weakref__",)

    if TYPE_CHECKING:
        @property
        def dtype(self) -> np.dtype: ...

        @property
        def shape(self) -> tuple[int, ...]: ...

    __array_priority__ = 1000

    def __bool__(self) -> bool:
        raise TypeError("array truth is ambiguous, use any() or all()")

    def __add__(self, other: _sig.Input) -> Expression: return Expression("add", self, other)
    def __radd__(self, other: _sig.Input) -> Expression: return Expression("add", other, self)
    def __sub__(self, other: _sig.Input) -> Expression: return Expression("subtract", self, other)
    def __rsub__(self, other: _sig.Input) -> Expression: return Expression("subtract", other, self)
    def __mul__(self, other: _sig.Input) -> Expression: return Expression("multiply", self, other)
    def __rmul__(self, other: _sig.Input) -> Expression: return Expression("multiply", other, self)
    def __truediv__(self, other: _sig.Input) -> Expression: return Expression("divide", self, other)
    def __rtruediv__(self, other: _sig.Input) -> Expression: return Expression("divide", other, self)
    def __floordiv__(self, other: _sig.Input) -> Expression: return Expression("floor_divide", self, other)
    def __rfloordiv__(self, other: _sig.Input) -> Expression: return Expression("floor_divide", other, self)
    def __mod__(self, other: _sig.Input) -> Expression: return Expression("remainder", self, other)
    def __rmod__(self, other: _sig.Input) -> Expression: return Expression("remainder", other, self)
    def __pow__(self, other: _sig.Input) -> Expression: return Expression("pow", self, other)
    def __rpow__(self, other: _sig.Input) -> Expression: return Expression("pow", other, self)
    def __and__(self, other: _sig.Input) -> Expression: return Expression("logical_and", self, other)
    def __rand__(self, other: _sig.Input) -> Expression: return Expression("logical_and", other, self)
    def __or__(self, other: _sig.Input) -> Expression: return Expression("logical_or", self, other)
    def __ror__(self, other: _sig.Input) -> Expression: return Expression("logical_or", other, self)
    def __xor__(self, other: _sig.Input) -> Expression: return Expression("logical_xor", self, other)
    def __rxor__(self, other: _sig.Input) -> Expression: return Expression("logical_xor", other, self)
    # Comparisons build elementwise expressions, just as ndarray comparisons return arrays.
    def __eq__(self, other: Any) -> Expression:  # type: ignore[override]
        return Expression("equal", self, other)
    def __ne__(self, other: Any) -> Expression:  # type: ignore[override]
        return Expression("not_equal", self, other)
    def __gt__(self, other: _sig.Input) -> Expression: return Expression("greater", self, other)
    def __ge__(self, other: _sig.Input) -> Expression: return Expression("greater_equal", self, other)
    def __lt__(self, other: _sig.Input) -> Expression: return Expression("less", self, other)
    def __le__(self, other: _sig.Input) -> Expression: return Expression("less_equal", self, other)
    def __invert__(self) -> "Expression": return Expression("logical_not", self)
    def __neg__(self) -> Expression: return Expression("negate", self)
    def __abs__(self) -> "Expression": return Expression("magnitude" if self.dtype.kind == "c" else "abs", self)
    def __matmul__(self, other: _sig.Input) -> _sig.Applied:
        return _radix.tensor._matrix_operator(self, other)

    def __rmatmul__(self, other: _sig.Input) -> _sig.Applied:
        return _radix.tensor._matrix_operator(other, self)

    def __array_function__(self, func: Callable[..., object], types: tuple[type, ...],
                           args: tuple[Any, ...], kwargs: dict[str, Any]) -> object:
        if func is np.where and len(args)==3 and not kwargs:
            return Expression("where", *args)
        if func is np.clip and len(args)==3 and not kwargs:
            return Expression("clip", *args)
        if func in (np.real, np.imag, np.angle) and not kwargs:
            return Expression(func.__name__, args[0], complex_domain=True)
        if func is np.shape:
            return self.shape
        return NotImplemented

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> object:
        if method != "__call__" or set(kwargs) - {"out"}:
            return NotImplemented
        out = kwargs.get("out")
        if ufunc is np.matmul:
            return _radix.tensor._matrix_operator(*inputs, out=None if out is None else out[0])
        op = ALIASES.get(ufunc.__name__, ufunc.__name__)
        if op == "abs" and self.dtype.kind == "c":
            op = "magnitude"
        expr: Expression | tuple[Expression, ...]
        if op in MULTI:
            expr = tuple(Expression(name, *inputs) for name in MULTI[op])
        elif op in OPS:
            expr = Expression(op, *inputs)
            out = None if out is None else out[0]
        else:
            return NotImplemented
        return expr if out is None else evaluate(expr, out=out)

    @overload
    def eval(self, *, out: _sig.Destination, device: _sig.Target = ...) -> _sig.Destination: ...
    @overload
    def eval(self, *, out: None = ..., device: _sig.Target = ...) -> _sig.Eager: ...

    def eval(self, *, out: _sig.Out = None, device: _sig.Target = None) -> _sig.Eager:
        return evaluate(self, out=out, device=device)

    def astype(self: _sig.Node, dtype: DTypeLike, *, casting: _sig.Casting = "safe", copy: bool = True) -> _sig.Node:
        return core.astype(self, dtype, casting=casting, copy=copy)

    def sum(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
            device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.sum(self, axis, keepdims=keepdims, out=out, device=device)

    def mean(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
             device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.mean(self, axis, keepdims=keepdims, out=out, device=device)

    def prod(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
             device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.prod(self, axis, keepdims=keepdims, out=out, device=device)

    def min(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
            device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.min(self, axis, keepdims=keepdims, out=out, device=device)

    def max(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
            device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.max(self, axis, keepdims=keepdims, out=out, device=device)

    def norm(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
             device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.norm(self, axis, keepdims=keepdims, out=out, device=device)

    def all(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
            device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.all(self, axis, keepdims=keepdims, out=out, device=device)

    def any(self, axis: _sig.Axis = None, *, keepdims: bool = False, out: _sig.Out = None,
            device: _sig.Target = None) -> _sig.Eager | Expression:
        return _radix.tensor.any(self, axis, keepdims=keepdims, out=out, device=device)


def operand(x: _sig.Input) -> _sig.Value:
    if isinstance(x, Operators):
        return cast("_sig.Value", x)
    return np.asarray(x)


class Expression(Operators):
    """The register precision and public result dtype may differ, e.g. for predicates."""
    __slots__ = ("op", "args", "dtype", "compute", "shape", "_metadata", "operands", "axes", "keepdims")

    dtype: np.dtype
    shape: tuple[int, ...]

    def __init__(self, op: str | None, *args: _sig.Input, dtype: DTypeLike | None = None,
                 complex_domain: bool = False, real_only: bool = False,
                 axes: tuple[int, ...] | None = None, keepdims: bool = False) -> None:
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
            self.compute, self.dtype = _native.collective_type(op, types, complex_domain)
            self.operands = (self.compute,) * len(types)
            self.shape = _native.collective_shape(
                op, self.args[0].shape, self.args[1].shape if len(args) == 2 else (),
                self.axes, self.keepdims)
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

    def __bool__(self) -> bool:
        if self.op in ("any", "all") and self.shape == ():
            return bool(self.numpy()[()])
        return super().__bool__()

    def numpy(self) -> np.ndarray:
        result = self.eval()
        return result.numpy() if isinstance(result, _radix.gpu.Array) else np.asarray(result, dtype=self.dtype)

    def __array__(self, dtype: DTypeLike | None = None, copy: bool | None = None) -> np.ndarray:
        if copy is False:
            raise ValueError("a deferred result requires evaluation")
        return np.asarray(self.numpy(), dtype=dtype)


def lazy(x: _sig.Input) -> Expression:
    """Wrap a value as an expression input, deferring computation until evaluation."""
    return x if isinstance(x, Expression) else Expression(None, x)


def _validate_node(value: Expression) -> None:
    if value._metadata != tuple((a.shape, a.dtype) for a in value.args):
        raise core.ShapeError("borrowed input shape or dtype changed")


def _lower(roots: Sequence[Expression], selected: int, *,
           explicit: set[int] | None = None) -> tuple[list[_sig.Value], _native.TypedProgram]:
    """Iterative postorder lowering shared by planning and both executors."""
    registers = _sig.REGISTER_DTYPES
    inputs: list[_sig.Value] = []
    types: list[np.dtype] = []
    steps: list[_Step] = []
    seen: dict[tuple[int, np.dtype], int] = {}

    def append(op: str, compute: np.dtype, regs: list[int], axes: tuple[int, ...] | None = None,
               keep: bool = False) -> int:
        steps.append((op, compute, regs + [regs[0]]*(3-len(regs)), axes, keep))
        return -len(steps)

    def key(value: object, required: np.dtype) -> tuple[int, np.dtype]:
        return id(value), required

    stack: list[tuple[_sig.Value, np.dtype, bool]] = [(root, root.dtype, False) for root in reversed(roots)]
    while stack:
        value, required, ready = stack.pop()
        token = key(value, required)
        if token in seen:
            continue
        if isinstance(value, Expression) and not ready:
            _validate_node(value)
        if isinstance(value, Expression) and value.op is None:
            child = value.args[0]
            if ready:
                seen[token] = seen[key(child, required)]
            else:
                stack.extend(((value, required, True), (child, required, False)))
            continue

        # Keep a single register for the original dtype before promotion.
        # A host input can then be rebound to an equivalent resident view.
        if required != value.dtype and value.dtype in registers:
            if ready:
                seen[token] = append("cast", required, [seen[key(value, value.dtype)]])
            else:
                stack.extend(((value, required, True), (value, value.dtype, False)))
            continue

        if not isinstance(value, Expression) or value.dtype not in registers:
            if isinstance(value, Expression):
                # Materialize a deferred host cast before promoting its result.
                if selected >= 0:
                    raise TypeError("unsupported GPU storage type")
                if value.op != "cast" or required not in registers:
                    raise TypeError("unsupported result storage for execution plan")
            seen[token] = len(inputs)
            inputs.append(value)
            types.append(required)
            continue

        assert value.op is not None  # leaves are bound above
        operands = value.operands
        if value.op == "cast" and operands[0] not in registers:
            # An explicit integer cast must not saturate like ldexp.
            child = value.args[0]
            if isinstance(child, Expression) and child.op is None:
                _validate_node(child)
                child = child.args[0]
            if isinstance(child, Expression) and selected >= 0:
                raise TypeError("unsupported GPU storage type")
            if explicit is not None:
                explicit.add(len(inputs))
            seen[token] = append("cast", required, [len(inputs)])
            inputs.append(child)
            types.append(required)
        elif ready:
            regs = [seen[key(a, dt)] for a, dt in zip(value.args, operands)]
            seen[token] = append(value.op, value.compute, regs, value.axes, value.keepdims)
        else:
            stack.append((value, required, True))
            stack.extend((a, dt, False) for a, dt in zip(reversed(value.args), reversed(operands)))

    def register(i: int) -> int:
        return i if i >= 0 else len(inputs)-i-1

    code = [(op, dt, *map(register, regs), axes, keep) for op, dt, regs, axes, keep in steps]
    outputs = [register(seen[key(x, x.dtype)]) for x in roots]
    return inputs, _native.TypedProgram(types, code, outputs)


def _check_host_aliases(inputs: Sequence[_sig.Value], outputs: Sequence[_sig.Out],
                        program: _native.TypedProgram) -> None:
    if len(outputs) != 1 or not isinstance(outputs[0], np.ndarray):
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


def _devices(value: object) -> set[int]:
    array_type = _radix.gpu.Array
    found: set[int] = set()
    seen: set[int] = set()
    stack = [value]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Expression):
            stack.extend(node.args)
        elif isinstance(node, array_type):
            found.add(node.device)
    return found


def _resident(value: object) -> bool:
    return bool(_devices(value))


def _apply(expr: Expression, *, out: _sig.Out, device: _sig.Target) -> _sig.Eager | Expression:
    if out is None and device is None and any(isinstance(a, Expression) for a in expr.args):
        return expr
    return evaluate(expr, out=out, device=device)


def _real(op: str, *args: _sig.Input, out: _sig.Out = None,
          device: _sig.Target = None) -> _sig.Eager | Expression:
    return _apply(Expression(op, *args, real_only=True), out=out, device=device)


def _entry(name: str, arity: int, apply: _Apply) -> _Entry:
    """Give native and deferred calls the same keyword names and positional order."""
    if name == "where":
        def where(condition, x, y, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((condition, x, y), out, device)
        return where
    if name == "ldexp":
        def scale(x, exponent, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((x, exponent), out, device)
        return scale
    if name == "atan2":
        def angle(y, x, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((y, x), out, device)
        return angle
    if name == "clip":
        def clip(x, lo, hi, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((x, lo, hi), out, device)
        return clip
    if arity == 1:
        def unary(x, *, out=None, device=None):
            # type: (_sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((x,), out, device)
        return unary
    if arity == 2:
        def binary(x, y, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((x, y), out, device)
        return binary
    if arity == 3:
        def ternary(x, y, z, *, out=None, device=None):
            # type: (_sig.Input, _sig.Input, _sig.Input, _sig.Outputs, _sig.Target) -> _sig.Applied
            return apply((x, y, z), out, device)
        return ternary
    raise ValueError(f"unsupported arity {arity} for {name}")


def function(name: str, *, complex_domain: bool = False, real_only: bool = False) -> _Entry:
    """Build a public entry from the same schema used for native validation."""
    def apply(args: tuple[_sig.Input, ...], out: _sig.Outputs, device: _sig.Target) -> _sig.Applied:
        def node(op: str) -> Expression:
            return Expression(op, *args, complex_domain=complex_domain, real_only=real_only)
        if name in MULTI:
            nodes = tuple(map(node, MULTI[name]))
            if out is None and device is None and any(isinstance(a, Expression) for a in args):
                return nodes
            return evaluate(nodes, out=out, device=device)
        if isinstance(out, tuple):
            raise TypeError("expected one output array")
        return _apply(node(name), out=out, device=device)
    arity = OPS[MULTI[name][0] if name in MULTI else name][0]
    call = _entry(name, arity, apply)
    call.__name__ = call.__qualname__ = name
    domain = "complex" if complex_domain else "elementary" if real_only and name != "divmod" else "arithmetic"
    call.__module__ = f"radix.{domain}"
    call.__doc__ = f"Elementwise {name}. Accepts broadcast inputs, out= and device=."
    return call


def _overlaps(a: object, b: object) -> bool:
    if isinstance(a, _radix.gpu.Array) and isinstance(b, _radix.gpu.Array):
        return a._native_view.overlaps(b._native_view)
    return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.shares_memory(a, b)


@overload
def evaluate(expr: tuple[_sig.Input, ...], *, out: _sig.Destinations,
             device: _sig.Target = ...) -> _sig.Destinations: ...
@overload
def evaluate(expr: _sig.Input, *, out: _sig.Destination,
             device: _sig.Target = ...) -> _sig.Destination: ...
@overload
def evaluate(expr: tuple[_sig.Input, ...], *, out: tuple[_sig.Out, ...] | None = ...,
             device: _sig.Target = ...) -> tuple[_sig.Eager, ...]: ...
@overload
def evaluate(expr: _sig.Input, *, out: _sig.Out = ..., device: _sig.Target = ...) -> _sig.Eager: ...


def evaluate(expr: _sig.Input | tuple[_sig.Input, ...], *, out: _sig.Outputs = None,
             device: _sig.Target = None) -> _sig.Evaluated:
    """Evaluate single or multiple output graphs, validating destinations first."""
    if isinstance(expr, tuple):
        gpu = _radix.gpu
        outputs = (None,)*len(expr) if out is None else out
        if not isinstance(outputs, tuple) or len(outputs) != len(expr):
            raise TypeError("expected one output per result")
        if expr and all(isinstance(x, (Expression, gpu.Array, np.ndarray)) and x.dtype in _sig.REGISTER_DTYPES
                        for x in expr):
            from ._planning import execute
            return execute(expr, device=device, out=outputs)
        # A tuple may include Python scalars and lists. Check the same
        # metadata that evaluation will use, before writing any destination.
        leaves = tuple(map(operand, expr))
        for x, dst in zip(leaves, outputs):
            if dst is not None:
                core._validate_out(dst, x.shape, x.dtype)
        devices = set().union(*(_devices(x) for x in (*leaves, *outputs)))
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
        values = [_evaluate(x, None, device, dst is not None) for x, dst in zip(leaves, outputs)]
        # A leaf or no-op cast may return borrowed storage. Snapshot it before
        # another destination overwrites it, including results without an out.
        for i, value in enumerate(values):
            if isinstance(value, (np.ndarray, gpu.Array)) and any(
                    j != i and _overlaps(value, dst) for j, dst in enumerate(outputs)):
                values[i] = value.copy()
        return tuple(core._write(v, dst) for v, dst in zip(values, outputs))
    if isinstance(out, tuple):
        raise TypeError("expected one output array")
    return _evaluate(expr, out, device, False)


def _evaluate(expr: _sig.Input, out: _sig.Out, device: _sig.Target, keep_on_device: bool) -> _sig.Eager:
    gpu = _radix.gpu
    root = expr if isinstance(expr, gpu.Array) else lazy(expr)
    if isinstance(root, Expression) and root.op is not None and root.dtype in _sig.REGISTER_DTYPES:
        from ._planning import execute
        return cast("_sig.Eager", execute(root, device=device, out=out, keep=keep_on_device))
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
    source = root.args[0]
    if isinstance(source, Expression) and source.op is None:
        _validate_node(source)
        source = source.args[0]
    if isinstance(source, Expression):
        target = device if selected < 0 else f"gpu:{selected}"
        child = cast("_sig.Buffer", _evaluate(source, None, target, True))
    else:
        child = source
    if root.op == "cast":
        if child.dtype == root.dtype:
            child = child.copy()
        elif not isinstance(child, gpu.Array):
            child = child.astype(root.dtype)
    if selected >= 0:
        resident_value = gpu._coerce(child, selected, root.dtype)
        if resident or keep_on_device or isinstance(out, gpu.Array):
            return core._write(resident_value, out)
        result = resident_value.numpy()
    else:
        result = np.require(child, dtype=root.dtype, requirements=["A"])
    if result.shape != root.shape:
        raise core.ShapeError("borrowed input shape changed")
    if out is None and not keep_on_device and result.ndim == 0:
        return cast("_sig.Eager", result.item())
    return core._write(result, out)


def fuse(fn: Callable[..., _sig.Input | tuple[_sig.Input, ...]]) -> Callable[..., _sig.Evaluated]:
    """Trace arithmetic on borrowed arguments and evaluate in one execution scope."""
    @wraps(fn)
    def fused(*args: _sig.Input, out: _sig.Outputs = None, device: _sig.Target = None,
              **kwargs: _sig.Input) -> _sig.Evaluated:
        expression = fn(*(lazy(a) for a in args), **{k: lazy(v) for k, v in kwargs.items()})
        if isinstance(expression, tuple):
            if out is not None and not isinstance(out, tuple):
                raise TypeError("expected one output per result")
            return evaluate(expression, out=out, device=device)
        if isinstance(out, tuple):
            raise TypeError("expected one output array")
        return evaluate(expression, out=out, device=device)
    return fused
