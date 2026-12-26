"""Shape-specialized tensor graphs and replaceable storage bindings."""
from dataclasses import dataclass, field
import math
from typing import NamedTuple

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Expression, _check_host_aliases, _devices, _lower, _overlaps, lazy, operand


class Block(NamedTuple):
    begin: int
    end: int
    inputs: tuple
    outputs: tuple
    route: str
    release: tuple
    shape: tuple
    temporary_bytes: int
    read_bytes: int
    instructions: tuple
    storage_shape: tuple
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


_DEFAULT = object()


def _views(arrays):
    from . import gpu
    return [a._native_view if isinstance(a, gpu.Array) else None for a in arrays]


def _targets(out, multiple, count):
    targets = ((None,)*count if out is None else out) if multiple else (out,)
    if not isinstance(targets, tuple) or len(targets) != count:
        raise core.ShapeError("expected one output per result")
    return targets


@dataclass(frozen=True, eq=False)
class _Graph:
    native: object
    program: object
    index: int
    multiple: bool
    metadata: tuple
    explicit: frozenset
    shapes: tuple
    mappings: tuple
    resident: tuple

    def validate(self, inputs, targets):
        from . import gpu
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
        types = self.program.types
        for i, (reg, dst) in enumerate(zip(self.program.outputs, targets)):
            if dst is not None:
                core._validate_out(dst, self.shapes[reg], types[reg])
                if isinstance(dst, np.ndarray) and any(_overlaps(dst, other) for other in targets[:i]):
                    raise core.ShapeError("overlapping tuple outputs")
        if self.index < 0 and (self.multiple or self.program.operations):
            _check_host_aliases(inputs, targets, self.program)

    def bind(self, inputs, targets, keep=False):
        self.validate(inputs, targets)
        # Fresh inputs are packed once per distinct value on zero-stride axes.
        strides = tuple(tuple(x.strides) for x in inputs)
        host = tuple(isinstance(dst, np.ndarray) or
                     (dst is None and not (keep or resident))
                     for dst, resident in zip(targets, self.resident))
        args = self.native.describe(_views(inputs), _views(targets), strides, host)
        (limit, steps, schedule, last, peak, temporary, reads, staged, bound, order, storage,
         upload, writeback, download, direct) = args
        storage = tuple(map(tuple, storage))
        locations = tuple("host" if self.index < 0 or direct[i] else "download" if h else "device"
                          for i, h in enumerate(host))
        outputs = tuple(self.program.outputs)
        blocks = []
        live = high = 0
        sizes = [math.prod(s) * dt.itemsize for s, dt in zip(storage, self.program.types)]
        for begin, end, src, dst, route, scratch, read, groups, stage, rows in schedule:
            release = tuple(i for i in src if i >= len(inputs) and last[i] < end)
            live += sum(sizes[i] for i in dst if last[i] < len(order))
            high = max(high, live)
            live -= sum(sizes[i] for i in release)
            blocks.append(Block(begin, end, tuple(src), tuple(dst), route, release,
                                self.shapes[dst[0]], scratch, read, tuple(order[begin:end]),
                                storage[dst[0]], groups, stage, rows))
        resources = Resources(high, upload, writeback, download, reads)
        return ExecutionPlan("cpu" if self.index < 0 else f"gpu:{self.index}",
                             self.shapes[outputs[0]], self.program.types, self.program.operations,
                             outputs, tuple(blocks), limit, steps, peak, temporary, tuple(staged),
                             reads, self.shapes, self.mappings, storage, locations, resources,
                             inputs, targets, self, bound, strides)


@dataclass(frozen=True, eq=False)
class ExecutionPlan:
    """A native schedule plus borrowed bindings. Rebinding never retraces the graph."""
    device: str
    shape: tuple
    types: tuple
    operations: tuple
    outputs: tuple
    blocks: tuple
    buffer_limit: int
    instruction_limit: int
    peak_intermediates: int
    temporary_bytes: int
    staged_outputs: tuple
    read_bytes: int
    shapes: tuple
    mappings: tuple
    storage_shapes: tuple
    output_locations: tuple
    resources: Resources
    inputs: tuple = field(repr=False)
    _targets: tuple = field(repr=False)
    _graph: _Graph = field(repr=False)
    _bound: object = field(repr=False)
    _strides: tuple = field(repr=False)

    @property
    def output_shapes(self):
        return tuple(self.shapes[i] for i in self.outputs)

    def bind(self, *inputs, out=_DEFAULT):
        """Replace inputs in plan.inputs order, or replace just the destinations."""
        args = tuple(map(operand, inputs)) if inputs else self.inputs
        targets = self._targets if out is _DEFAULT else _targets(out, self._graph.multiple, len(self.outputs))
        if any(isinstance(a, Expression) for a in inputs):
            raise TypeError("rebind arrays or scalars, not expressions")
        return self._graph.bind(args, targets)

    def execute(self, *inputs, out=_DEFAULT):
        """Execute with the original buffers or replacement bindings."""
        if inputs or out is not _DEFAULT:
            return self.bind(*inputs, out=out)._run(False)
        return self._run(False)

    __call__ = execute

    def _run(self, keep):
        from . import gpu
        graph = self._graph
        graph.validate(self.inputs, self._targets)
        if graph.index >= 0 and keep and any(
                dst is None and loc != "device" for loc, dst in zip(self.output_locations, self._targets)):
            return graph.bind(self.inputs, self._targets, keep=True)._run(True)
        if tuple(tuple(x.strides) for x in self.inputs) != self._strides:
            raise core.ShapeError("input strides changed, rebind the plan")
        data = []
        for i, (x, dtype) in enumerate(zip(self.inputs, self.types)):
            if isinstance(x, Expression):
                x = x.numpy()
            compact = self.storage_shapes[i]
            if isinstance(x, np.ndarray) and compact != x.shape:
                x = x[tuple(slice(n) for n in compact)]
            if (i not in graph.explicit and dtype == np.dtype("i4") and
                    x.dtype != dtype and x.dtype.kind in "iu"):
                x = np.clip(x, 0 if x.dtype.kind == "u" else -4096, 4096)
            value = (gpu._coerce(x, graph.index, dtype) if graph.index >= 0 else
                     np.require(x, dtype=dtype, requirements=["A"]))
            if value.shape != self.shapes[i]:
                value = (value.broadcast_to(self.shapes[i]) if graph.index >= 0 else
                         np.broadcast_to(value, self.shapes[i]))
            data.append(value)
        if graph.index < 0:
            values = graph.native.run_cpu(data)
        else:
            storage = self._bound.run(_views(data))
            values = [dst if isinstance(dst, gpu.Array) else a if isinstance(a, np.ndarray) else gpu.Array(a)
                      for dst, a in zip(self._targets, storage)]

        def finish(value, dst, resident):
            if isinstance(dst, gpu.Array):
                return dst
            if isinstance(value, gpu.Array):
                if dst is None and (keep or resident):
                    return value
                value = value.numpy()
            if dst is None and not value.ndim and not keep:
                return value.item()
            return core._write(value, dst)

        result = tuple(map(finish, values, self._targets, graph.resident))
        return result if graph.multiple else result[0]


def plan(expr, *, device=None, out=None, _host=False):
    """Compile one or more roots without allocating or submitting device work."""
    multiple = isinstance(expr, tuple)
    roots = tuple(map(lazy, expr)) if multiple else (lazy(expr),)
    if not roots:
        raise core.ShapeError("expected at least one result")
    targets = _targets(out, multiple, len(roots))
    sources = tuple(map(_devices, roots))
    devices = set().union(*sources, *map(_devices, targets))
    index = core._device(device)
    if devices:
        if len(devices) != 1 or device == "cpu" or index >= 0 and index not in devices:
            raise ValueError("graph bindings must share a device")
        index = next(iter(devices))
    explicit = set()
    inputs, program = _lower(roots, index, explicit=explicit)
    native = _native.Executable(program, [a.shape for a in inputs], index)
    graph = _Graph(native, program, index, multiple, tuple((x.shape, x.dtype) for x in inputs),
                   frozenset(explicit), tuple(map(tuple, native.shapes)),
                   tuple(tuple(map(tuple, step)) for step in native.mappings), tuple(bool(source) and not _host for source in sources))
    return graph.bind(tuple(inputs), targets)
