"""Array and target types shared by the dynamic Python entry points."""
from typing import TYPE_CHECKING, Any, ForwardRef, Literal, SupportsIndex, TypeAlias, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ._expression import Expression as Expression, Operators as Operators
    from .gpu import Array as Array
else:
    # The array classes themselves use these aliases. Keep the import acyclic,
    # but let typing.get_type_hints resolve the classes after initialization.
    import radix as _radix
    Operators = ForwardRef("_radix._expression.Operators", module=__name__)
    Expression = ForwardRef("_radix.tensor.Expression", module=__name__)
    Array = ForwardRef("_radix.gpu.Array", module=__name__)

# Register types accepted by the native program on CPU and GPU. NumPy
# storage outside this set is converted at a host input boundary.
REGISTER_DTYPES = frozenset(map(np.dtype, ("?", "i4", "f4", "f8", "c8", "c16")))

Node = TypeVar("Node", bound=Operators)
Target: TypeAlias = str | SupportsIndex | None
Axis: TypeAlias = SupportsIndex | tuple[SupportsIndex, ...] | None
Casting: TypeAlias = Literal["safe", "same_kind", "unsafe"]
Input: TypeAlias = ArrayLike | Operators
Buffer: TypeAlias = NDArray[Any] | Array
Destination = TypeVar("Destination", bound=Buffer)
Destinations = TypeVar("Destinations", bound=tuple[Buffer, ...])
Out: TypeAlias = Buffer | None
Outputs: TypeAlias = Out | tuple[Out, ...]
Value: TypeAlias = Buffer | Expression
Eager: TypeAlias = Buffer | complex | np.generic
Evaluated: TypeAlias = Eager | tuple[Eager, ...]
Applied: TypeAlias = Evaluated | Expression | tuple[Expression, ...]
