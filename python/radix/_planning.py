"""Shape-specialized tensor graphs and replaceable storage bindings."""
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
import math
import operator
from types import EllipsisType
from typing import Literal, NamedTuple, overload, cast

import numpy as np

import radix as _radix
from . import _types as _sig, core
from ._core import core as _native
from ._expression import Expression, _apply, _check_host_aliases, _devices, _lower, _overlaps, lazy, operand

_Roots = _sig.Input | tuple[_sig.Input, ...]
_Inputs = tuple[_sig.Value, ...]
_Bindings = tuple[_sig.Out, ...]
_DeviceViews = tuple[tuple[_sig.Array, _native.DeviceView], ...]

_Shape = tuple[int, ...]
_Shapes = tuple[_Shape, ...]


class Block(NamedTuple):
    begin: int
    end: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    route: str
    release: tuple[int, ...]
    shape: _Shape
    temporary_bytes: int
    read_bytes: int
    instructions: tuple[int, ...]
    storage_shape: _Shape
    groups: int
    staged: bool
    rows: bool


class Resources(NamedTuple):
    """Payload bytes, excluding kernel metadata, driver caches and exceptional replay."""
    intermediate_bytes: int
    upload_bytes: int
    writeback_bytes: int
    download_bytes: int
    review_bytes: int


def _views(arrays: Sequence[_sig.Value | None]) -> list[_native.DeviceView | None]:
    gpu = _radix.gpu
    return [a._native_view if isinstance(a, gpu.Array) else None for a in arrays]


def _targets(out: _sig.Outputs, multiple: bool, count: int) -> _Bindings:
    targets = ((None,)*count if out is None else out) if multiple else (out,)
    if not isinstance(targets, tuple) or len(targets) != count:
        raise core.ShapeError("expected one output per result")
    return cast("_Bindings", targets)


def _input_strides(inputs: _Inputs) -> _Shapes:
    # A deferred cast to a non-register dtype is materialized on the host
    # at execution time. It has no borrowed strides at binding time.
    return tuple(core._strides(x.shape, x.dtype.itemsize) if isinstance(x, Expression) else x.strides
                 for x in inputs)


def _whole_strides(x: np.ndarray) -> bool:
    # NumPy can align a complex array to half an element. HostView
    # describes steps in complete elements, including for overlapping views.
    return x.dtype.kind != "c" or all(
        n < 2 or step % x.itemsize == 0 for n, step in zip(x.shape, x.strides))


def _host_results(values: tuple[np.ndarray, ...], multiple: bool, keep: bool,
                  targets: _Bindings) -> _sig.Evaluated:
    if not multiple:
        value = values[0]
        return value if keep or value.ndim or targets[0] is not None else value.item()
    return values if keep else tuple(v if v.ndim or dst is not None else v.item()
                                     for v, dst in zip(values, targets))


@dataclass(frozen=True, eq=False)
class _Graph:
    native: _native.Executable
    program: _native.TypedProgram
    index: int
    multiple: bool
    metadata: tuple[tuple[_Shape, np.dtype], ...]
    explicit: frozenset[int]
    resident: tuple[bool, ...]

    @cached_property
    def shapes(self) -> _Shapes:
        return tuple(map(tuple, self.native.shapes))

    @cached_property
    def mappings(self) -> tuple[_Shapes, ...]:
        return tuple(tuple(map(tuple, step)) for step in self.native.mappings)

    @cached_property
    def types(self) -> tuple[np.dtype, ...]:
        return self.program.types

    @cached_property
    def outputs(self) -> tuple[int, ...]:
        return tuple(self.program.outputs)

    @cached_property
    def operations(self) -> tuple[str, ...]:
        return self.program.operations

    def native_inputs(self, inputs: _Inputs) -> bool:
        return self.index < 0 and all(
            type(x) is np.ndarray and x.dtype == dtype and x.flags.aligned and _whole_strides(x)
            for x, dtype in zip(inputs, self.types))

    def validate(self, inputs: _Inputs, targets: _Bindings) -> None:
        gpu = _radix.gpu
        if len(inputs) != len(self.metadata):
            raise core.ShapeError("incorrect plan input count")
        for a, (shape, dtype) in zip(inputs, self.metadata):
            if a.shape != shape:
                raise core.ShapeError("input shape does not match plan")
            if a.dtype != dtype:
                raise TypeError("input dtype does not match plan")
        for x in (*inputs, *targets):
            if isinstance(x, gpu.Array) and x.device != self.index:
                raise ValueError("graph bindings must share a device")
        for i, (reg, dst) in enumerate(zip(self.outputs, targets)):
            if dst is not None:
                core._validate_out(dst, self.shapes[reg], self.types[reg])
                if isinstance(dst, np.ndarray) and any(_overlaps(dst, other) for other in targets[:i]):
                    raise core.ShapeError("overlapping tuple outputs")
        if self.index < 0 and (self.multiple or self.operations):
            _check_host_aliases(inputs, targets, self.program)

    def bind(self, inputs: _Inputs, targets: _Bindings, keep: bool = False) -> "ExecutionPlan":
        self.validate(inputs, targets)
        # Fresh inputs are packed once per distinct value on zero-stride axes.
        strides = _input_strides(inputs)
        host = tuple(isinstance(dst, np.ndarray) or
                     (dst is None and not (keep or resident))
                     for dst, resident in zip(targets, self.resident))
        args = self.native.describe(_views(inputs), _views(targets), strides, host)
        bound: _native.HostPlan | _native.BoundPlan | None
        (limit, steps, schedule, last, peak, temporary, reads, staged, bound, order, raw_shapes,
         upload, writeback, download, direct) = args
        storage = tuple(map(tuple, raw_shapes))
        locations = tuple("host" if self.index < 0 or direct[i] else "download" if h else "device"
                          for i, h in enumerate(host))
        outputs = self.outputs
        blocks = []
        live = high = 0
        sizes = [math.prod(s) * dt.itemsize for s, dt in zip(storage, self.types)]
        for begin, end, src, dst, route, scratch, read, groups, stage, rows in schedule:
            release = tuple(i for i in src if i >= len(inputs) and last[i] < end)
            live += sum(sizes[i] for i in dst if last[i] < len(order))
            high = max(high, live)
            live -= sum(sizes[i] for i in release)
            blocks.append(Block(begin, end, tuple(src), tuple(dst), route, release,
                                self.shapes[dst[0]], scratch, read, tuple(order[begin:end]),
                                storage[dst[0]], groups, stage, rows))
        resources = Resources(high, upload, writeback, download, reads)
        if self.native_inputs(inputs) and all(dst is None or type(dst) is np.ndarray for dst in targets):
            bound = _native.HostPlan(self.native, inputs, targets)
        # The GPU view geometry stays fixed while the allocation's contents
        # can change. Every launch reads the latest values.
        resident: _DeviceViews = ()
        if self.index >= 0 and all(location == "device" for location in locations):
            gpu = _radix.gpu
            arrays = inputs + tuple(dst for dst in targets if dst is not None)
            views = tuple((x, x._native_view) for x in arrays if type(x) is gpu.Array)
            if len(views) == len(arrays):
                resident = views
        return ExecutionPlan("cpu" if self.index < 0 else f"gpu:{self.index}",
                             self.shapes[outputs[0]], self.types, self.operations,
                             outputs, tuple(blocks), limit, steps, peak, temporary, tuple(staged),
                             reads, self.shapes, self.mappings, storage, locations, resources,
                             inputs, targets, self, bound, strides, resident)


@dataclass(frozen=True, eq=False)
class ExecutionPlan:
    """A native schedule plus borrowed bindings. Rebinding never retraces the graph."""
    device: str
    shape: _Shape
    types: tuple[np.dtype, ...]
    operations: tuple[str, ...]
    outputs: tuple[int, ...]
    blocks: tuple[Block, ...]
    buffer_limit: int
    instruction_limit: int
    peak_intermediates: int
    temporary_bytes: int
    staged_outputs: tuple[int, ...]
    read_bytes: int
    shapes: _Shapes
    mappings: tuple[_Shapes, ...]
    storage_shapes: _Shapes
    output_locations: tuple[str, ...]
    resources: Resources
    inputs: _Inputs = field(repr=False)
    _targets: _Bindings = field(repr=False)
    _graph: _Graph = field(repr=False)
    _bound: _native.HostPlan | _native.BoundPlan | None = field(repr=False)
    _strides: _Shapes = field(repr=False)
    _resident: _DeviceViews = field(repr=False)

    @property
    def output_shapes(self) -> _Shapes:
        return tuple(self.shapes[i] for i in self.outputs)

    def bind(self, *inputs: "_sig.Input", out: "_sig.Outputs | EllipsisType" = ...) -> "ExecutionPlan":
        """Replace inputs in plan.inputs order, or replace just the destinations."""
        args = tuple(map(operand, inputs)) if inputs else self.inputs
        targets = self._targets if out is ... else _targets(out, self._graph.multiple, len(self.outputs))
        if any(isinstance(a, Expression) for a in inputs):
            raise TypeError("rebind arrays or scalars, not expressions")
        return self._graph.bind(args, targets)

    @overload
    def execute(self, *inputs: _sig.Input, out: _sig.Destination) -> _sig.Destination: ...
    @overload
    def execute(self, *inputs: _sig.Input, out: _sig.Destinations) -> _sig.Destinations: ...
    @overload
    def execute(self, *inputs: _sig.Input, out: _sig.Outputs | EllipsisType = ...) -> _sig.Evaluated: ...

    def execute(self, *inputs: "_sig.Input", out: "_sig.Outputs | EllipsisType" = ...) -> "_sig.Evaluated":
        """Execute with the original buffers or replacement bindings."""
        if inputs or out is not ...:
            return self.bind(*inputs, out=out)._run(False)
        return self._run(False)

    __call__ = execute

    def _run(self, keep: bool) -> _sig.Evaluated:
        graph = self._graph
        if isinstance(self._bound, _native.HostPlan):
            host = self._bound.run()
            if host is not None:
                return _host_results(host, graph.multiple, keep, self._targets)

        gpu = _radix.gpu
        if self._resident and isinstance(self._bound, _native.BoundPlan):
            if any(x._native_view is not view for x, view in self._resident):
                raise core.ShapeError("device view changed, rebind the plan")
            resident_storage = self._bound.run()
            if not graph.multiple:
                dst = self._targets[0]
                return gpu.Array(resident_storage[0]) if dst is None else dst
            return tuple(gpu.Array(a) if dst is None else dst
                         for dst, a in zip(self._targets, resident_storage))
        graph.validate(self.inputs, self._targets)
        if graph.index >= 0 and keep and any(
                dst is None and loc != "device" for loc, dst in zip(self.output_locations, self._targets)):
            return graph.bind(self.inputs, self._targets, keep=True)._run(True)
        if _input_strides(self.inputs) != self._strides:
            raise core.ShapeError("input strides changed, rebind the plan")
        data: list[_sig.Buffer] = []
        for i, (arg, dtype) in enumerate(zip(self.inputs, self.types)):
            x = arg.numpy() if isinstance(arg, Expression) else arg
            compact = self.storage_shapes[i]
            if isinstance(x, np.ndarray) and compact != x.shape:
                x = x[tuple(slice(n) for n in compact)]
            if (isinstance(x, np.ndarray) and i not in graph.explicit and dtype == np.dtype("i4") and
                    x.dtype != dtype and x.dtype.kind in "iu"):
                x = np.clip(x, 0 if x.dtype.kind == "u" else -4096, 4096)
            if graph.index >= 0:
                device_input = gpu._coerce(x, graph.index, dtype)
                data.append(device_input if device_input.shape == self.shapes[i] else
                            device_input.broadcast_to(self.shapes[i]))
            else:
                packed = np.require(x, dtype=dtype, requirements=["A"])
                if not _whole_strides(packed):
                    packed = np.ascontiguousarray(packed)
                data.append(packed if packed.shape == self.shapes[i] else np.broadcast_to(packed, self.shapes[i]))
        values: Sequence[_sig.Buffer]
        if graph.index < 0:
            values = _native.run_cpu(graph.native, data)
        else:
            if not isinstance(self._bound, _native.BoundPlan):
                raise RuntimeError("device plan has no bound storage")
            storage = self._bound.run(_views(data))
            values = [dst if isinstance(dst, gpu.Array) else a if isinstance(a, np.ndarray) else gpu.Array(a)
                      for dst, a in zip(self._targets, storage)]

        def finish(value: _sig.Buffer, dst: _sig.Out, resident: bool) -> _sig.Eager:
            if isinstance(dst, gpu.Array):
                return dst
            if isinstance(value, gpu.Array):
                if dst is None and (keep or resident):
                    return value
                value = value.numpy()
            if dst is None and not value.ndim and not keep:
                return cast("_sig.Eager", value.item())
            return core._write(value, dst)

        result = tuple(map(finish, values, self._targets, graph.resident))
        return result if graph.multiple else result[0]


def _trace(expr: _Roots, device: _sig.Target, out: _sig.Outputs, host: bool) -> tuple[_Graph, _Inputs, _Bindings]:
    multiple = isinstance(expr, tuple)
    roots = tuple(map(lazy, expr)) if isinstance(expr, tuple) else (lazy(expr),)
    if not roots:
        raise core.ShapeError("expected at least one result")
    targets = _targets(out, multiple, len(roots))
    sources = tuple(map(_devices, roots))
    devices = set[int]().union(*sources, *map(_devices, targets))
    index = core._device(device)
    if devices:
        if len(devices) != 1 or device == "cpu" or index >= 0 and index not in devices:
            raise ValueError("graph bindings must share a device")
        index = next(iter(devices))
    explicit: set[int] = set()
    inputs, program = _lower(roots, index, explicit=explicit)
    native = _native.Executable(program, [a.shape for a in inputs], index)
    graph = _Graph(native, program, index, multiple, tuple((x.shape, x.dtype) for x in inputs),
                   frozenset(explicit), tuple(bool(source) and not host for source in sources))
    return graph, tuple(inputs), targets


def plan(expr: _Roots, *, device: _sig.Target = None, out: _sig.Outputs = None, host: bool = False) -> "ExecutionPlan":
    """Compile one or more roots without allocating or submitting device work."""
    graph, inputs, targets = _trace(expr, device, out, host)
    return graph.bind(inputs, targets)


def execute(expr: _Roots, *, device: _sig.Target = None, out: _sig.Outputs = None, host: bool = False,
            keep: bool = False) -> _sig.Evaluated:
    """Run a graph once. Direct CPU calls need no Python schedule or persistent binding."""
    graph, inputs, targets = _trace(expr, device, out, host)
    if graph.native_inputs(inputs) and all(dst is None for dst in targets):
        values = _native.run_cpu(graph.native, inputs)
        return _host_results(values, graph.multiple, keep, targets)
    return graph.bind(inputs, targets, keep=keep)._run(keep)


@overload
def collective(name: str, *inputs: _sig.Input, axis: _sig.Axis = ..., keepdims: bool = ..., out: _sig.Out = ...,
               device: _sig.Target = ..., complex_domain: bool = ..., inspect: Literal[True]) -> "ExecutionPlan": ...
@overload
def collective(name: str, *inputs: _sig.Input, axis: _sig.Axis = ..., keepdims: bool = ..., out: _sig.Out = ...,
               device: _sig.Target = ..., complex_domain: bool = ...,
               inspect: Literal[False] = ...) -> _sig.Applied: ...


def collective(name: str, *inputs: _sig.Input, axis: _sig.Axis = None, keepdims: bool = False,
               out: _sig.Out = None, device: _sig.Target = None, complex_domain: bool = False,
               inspect: bool = False) -> ExecutionPlan | _sig.Applied:
    axes = (None if axis is None else tuple(map(operator.index, axis))
            if isinstance(axis, tuple) else (operator.index(axis),))
    expr = Expression(name, *inputs, axes=axes, keepdims=keepdims, complex_domain=complex_domain)
    if not inspect and any(isinstance(x, Expression) for x in inputs):
        return _apply(expr, out=out, device=device)
    # Immediate reductions and inner products default to host results.
    # Matrix products follow the inputs unless a destination is supplied.
    host = name not in ("matvec", "vecmat", "matmul")
    if inspect:
        return plan(expr, device=device, out=out, host=host)
    value = execute(expr, device=device, out=out, host=host)
    return expr.dtype.type(value) if out is None and not expr.shape else value
