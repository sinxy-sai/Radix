"""Inspect typed graph partitioning without allocating device storage."""
from typing import NamedTuple
from math import prod

from . import core
from ._core import core as _native
from ._expression import _check_host_aliases, _devices, _lower, _overlaps, lazy


class Block(NamedTuple):
    begin: int
    end: int
    inputs: tuple
    outputs: tuple
    route: str
    release: tuple


class ExecutionPlan(NamedTuple):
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


def plan(expr, *, device=None, out=None):
    """Describe one broadcast domain. Temporary bytes count GPU graph buffers only."""
    from . import gpu
    if isinstance(expr, tuple):
        roots = tuple(map(lazy, expr))
        targets = (None,)*len(roots) if out is None else out
    else:
        roots, targets = (lazy(expr),), (out,)
    if not roots or not isinstance(targets, tuple) or len(roots) != len(targets):
        raise core.ShapeError("expected one output per result")
    shape = roots[0].shape
    if any(x.shape != shape for x in roots):
        raise core.ShapeError("a plan requires one output shape")
    for i, (x, dst) in enumerate(zip(roots, targets)):
        if dst is not None:
            core._validate_out(dst, shape, x.dtype)
            if any(_overlaps(dst, other) for other in targets[:i]):
                raise core.ShapeError("overlapping tuple outputs")
    devices = set().union(*(_devices(x) for x in (*roots, *targets)))
    index = core._device(device)
    if devices:
        if len(devices) != 1 or device == "cpu" or index >= 0 and index not in devices:
            raise ValueError("graph bindings must share a device")
        index = next(iter(devices))
    inputs, p = _lower(roots, index, inspect=True)
    limit, steps, schedule, last, peak = _native.execution_plan(p, index)
    operations, types, outputs = p.operations, p.types, tuple(p.outputs)
    if index < 0 and (isinstance(expr, tuple) or roots[0].op is not None):
        _check_host_aliases(inputs, targets, p)
    blocks, active = [], {}
    staged = set()
    if index >= 0:
        multiple = len(schedule)!=1 or any(i < len(inputs) for i in outputs)
        for i, dst in enumerate(targets):
            if isinstance(dst, gpu.Array) and any(
                    _overlaps(dst, x) and (multiple or not dst._native_view.identical(x._native_view))
                    for x in inputs):
                staged.add(i)
    extra = sum(types[outputs[i]].itemsize for i in staged)
    high = 0

    # execute_blocks binds the last destination for a repeated register.
    # A later block reads this exact view, including its offset and strides.
    final = {reg: i for i, reg in enumerate(outputs)}

    def flat(reg):
        if reg < len(inputs):
            a = inputs[reg]
            if a.shape != shape:
                return False
        else:
            i = final.get(reg)
            if i is None or i in staged:
                return True
            a = targets[i]
        return not isinstance(a, gpu.Array) or (a.is_contiguous and not a._origin)

    for begin, end, args, exported, conversion in schedule:
        route = "cpu"
        if index >= 0:
            direct = all(map(flat, args)) and all(map(flat, exported))
            name = operations[begin] if end-begin == 1 else "program"
            route = _native.gpu_route(index, name, types[len(inputs)+begin], direct)[0]
        for i in exported:
            if i not in outputs:
                active[i] = types[i].itemsize
        # The two-width converter has a flat destination. A strided final
        # target uses one additional dense result until the scatter completes.
        conversion_bytes = 0
        if conversion and not flat(exported[0]):
            conversion_bytes = types[exported[0]].itemsize
        high = max(high, sum(active.values()) + conversion_bytes)
        release = tuple(i for i in args if i in active and last[i] < end)
        for i in release:
            del active[i]
        blocks.append(Block(begin, end, tuple(args), tuple(exported), route, release))
    return ExecutionPlan("cpu" if index < 0 else f"gpu:{index}", shape, types, operations,
                         outputs, tuple(blocks), limit, steps, peak,
                         (high + extra)*prod(shape) if index >= 0 else 0, tuple(sorted(staged)))
