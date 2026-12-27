"""Typed plans, reductions and products for eager or deferred inputs."""
from typing import Protocol as _Protocol, SupportsIndex as _Index, TypeVar as _TypeVar, overload as _overload

import numpy as _np
from . import _signatures as _sig
from ._expression import Expression as Expression, evaluate as evaluate, fuse as fuse, lazy as lazy
from ._planning import ExecutionPlan as ExecutionPlan

__all__ = [
    "ExecutionPlan", "plan", "Expression", "lazy", "evaluate", "fuse",
    "sum", "mean", "prod", "min", "max", "norm", "all", "any",
    "dot", "vdot", "matvec", "vecmat", "matmul",
]

_B = _TypeVar("_B", bound=_sig.Buffer)
_S = _TypeVar("_S", covariant=True)
_Axis = _Index | tuple[_Index, ...] | None

def _matrix_operator(a: _sig.Input, b: _sig.Input, *, out: _sig.Out = ...) -> _sig.Applied: ...

def plan(expr: _sig.Input | tuple[_sig.Input, ...], *, device: _sig.Target = ...,
         out: _sig.Out | tuple[_sig.Out, ...] = ...) -> ExecutionPlan: ...

class _Reduction(_Protocol):
    @_overload
    def __call__(self, x: _sig.Input, axis: _Axis = ..., *, keepdims: bool = ...,
                 out: _B, device: _sig.Target = ...) -> _B: ...
    @_overload
    def __call__(self, x: Expression, axis: _Axis = ..., *, keepdims: bool = ...,
                 out: None = ..., device: None = ...) -> Expression: ...
    @_overload
    def __call__(self, x: _sig.Input, axis: _Axis = ..., *, keepdims: bool = ...,
                 out: None = ..., device: _sig.Target = ...) -> _sig.Result[_np.generic]: ...

class _Product(_Protocol[_S]):
    @_overload
    def __call__(self, a: _sig.Input, b: _sig.Input, *, device: _sig.Target = ..., out: _B) -> _B: ...
    @_overload
    def __call__(self, a: Expression, b: _sig.Input, *, device: None = ..., out: None = ...) -> Expression: ...
    @_overload
    def __call__(self, a: _sig.Input, b: Expression, *, device: None = ..., out: None = ...) -> Expression: ...
    @_overload
    def __call__(self, a: _sig.Input, b: _sig.Input, *, device: _sig.Target = ...,
                 out: None = ...) -> _S | _sig.Buffer | Expression: ...

sum: _Reduction
mean: _Reduction
prod: _Reduction
min: _Reduction
max: _Reduction
norm: _Reduction
all: _Reduction
any: _Reduction
dot: _Product[_np.generic]
vdot: _Product[_np.generic]
matvec: _Product[_sig.Buffer | Expression]
vecmat: _Product[_sig.Buffer | Expression]
matmul: _Product[_sig.Buffer | Expression]
