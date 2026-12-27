"""Build Python entries from the native operation catalog."""

from __future__ import annotations

from types import ModuleType

from . import _arrays, _types as _sig
from ._core import core as _core
from ._expression import OPS, Operators, _Entry, _entry, _real, function


def typed(module: ModuleType, name: str, doc: str, *, complex_domain: bool = False,
          real_only: bool = False) -> _Entry:
    """Bind a named operation whose general path uses the typed graph."""
    op = "magnitude" if complex_domain and name == "abs" else name
    entry = function(op, real_only=real_only, complex_domain=complex_domain)
    entry.__name__ = entry.__qualname__ = name
    entry.__doc__ = doc
    bound: _Entry = getattr(module, "_fast_" + name)(entry)
    return bound


def kernel(module: ModuleType, name: str, doc: str) -> _Entry:
    """Keep promotion, strided views and deferred calls outside the fast path."""
    arity = OPS[name][0]
    normalize = (_arrays.unary, _arrays.binary, _arrays.ternary)[arity - 1]
    write: _Entry = getattr(module, name + "_into")
    native: _Entry | None = getattr(module, name, None)

    def run(args: tuple[_sig.Input, ...], out: _sig.Outputs, device: _sig.Target) -> _sig.Applied:
        if isinstance(out, tuple):
            raise TypeError("expected one output array")
        if device is not None or _core.on_gpu() or isinstance(out, Operators) or any(
                isinstance(x, Operators) for x in args):
            return _real(name, *args, out=out, device=device)
        if out is not None or native is None or arity == 3:
            return write(*args, out, normalize)
        return native(*args, normalize)

    # Negation also accepts complex values in an arithmetic expression.
    entry = function(name) if name == "negate" else _entry(name, arity, run)
    entry.__name__ = entry.__qualname__ = name
    entry.__module__ = module.__name__.replace("._core.", ".")
    entry.__doc__ = doc
    bound: _Entry = getattr(module, "_fast_" + name)(entry)
    return bound
