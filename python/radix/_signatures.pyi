"""Shared call signatures for the operation catalog. No run-time imports."""
from typing import Any, Protocol, TypeAlias, TypeVar, overload

import numpy as np
from ._types import Buffer as Buffer, Input as Input, Out as Out, Target as Target, Applied as Applied
from .gpu import Array
from ._expression import Expression as Expression

Pair: TypeAlias = tuple[Out, None] | tuple[None, Out] | None
Scalar: TypeAlias = complex | np.number[Any] | np.bool_
_S = TypeVar("_S", covariant=True)
_T = TypeVar("_T", covariant=True)
_B = TypeVar("_B", bound=Buffer)
_C = TypeVar("_C", bound=Buffer)
Result: TypeAlias = _S | Buffer | Expression

class Unary(Protocol[_S]):
    @overload
    def __call__(self, x: Input, *, out: _B, device: Target = ...) -> _B: ...
    @overload
    def __call__(self, x: Expression, *, out: None = ..., device: None = ...) -> Expression: ...
    @overload
    def __call__(self, x: Array, *, out: None = ..., device: None = ...) -> Array: ...
    @overload
    def __call__(self, x: Scalar, *, out: None = ..., device: None = ...) -> _S: ...
    @overload
    def __call__(self, x: Input, *, out: None = ..., device: Target = ...) -> Result[_S]: ...

class Binary(Protocol[_S]):
    @overload
    def __call__(self, x: Input, y: Input, *, out: _B, device: Target = ...) -> _B: ...
    @overload
    def __call__(self, x: Expression, y: Input, *, out: None = ..., device: None = ...) -> Expression: ...
    @overload
    def __call__(self, x: Input, y: Expression, *, out: None = ..., device: None = ...) -> Expression: ...
    @overload
    def __call__(self, x: Scalar, y: Scalar, *, out: None = ..., device: None = ...) -> _S: ...
    @overload
    def __call__(self, x: Input, y: Input, *, out: None = ..., device: Target = ...) -> Result[_S]: ...

class Ternary(Protocol[_S]):
    @overload
    def __call__(self, x: Input, y: Input, z: Input, *, out: _B, device: Target = ...) -> _B: ...
    @overload
    def __call__(self, x: Scalar, y: Scalar, z: Scalar, *, out: None = ..., device: None = ...) -> _S: ...
    @overload
    def __call__(self, x: Input, y: Input, z: Input,
                 *, out: None = ..., device: Target = ...) -> Result[_S]: ...

class Split(Protocol[_S, _T]):
    @overload
    def __call__(self, x: Input, *, out: tuple[_B, _C], device: Target = ...) -> tuple[_B, _C]: ...
    @overload
    def __call__(self, x: Expression,
                 *, out: None = ..., device: None = ...) -> tuple[Expression, Expression]: ...
    @overload
    def __call__(self, x: Array, *, out: None = ..., device: None = ...) -> tuple[Array, Array]: ...
    @overload
    def __call__(self, x: Scalar, *, out: None = ..., device: None = ...) -> tuple[_S, _T]: ...
    @overload
    def __call__(self, x: Input, *, out: Pair = ..., device: Target = ...) -> tuple[Result[_S], Result[_T]]: ...
