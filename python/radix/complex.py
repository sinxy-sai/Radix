"""Complex arrays, elementary functions and compensated linear algebra."""
from ._expression import FRONTENDS as _frontends, function as _function
from .tensor import _collective


_elementwise = (*(op for op, (_, cx, _) in _frontends.items() if cx), "sincos")
for _op in _elementwise:
    globals()[_op] = _function(_op, complex_domain=True)
abs = _function("magnitude", complex_domain=True)
__all__ = [*_elementwise, "abs", "dot", "vdot", "matmul"]


def dot(x, y, *, device=None, out=None):
    return _collective("dot", x, y, complex_domain=True, device=device, out=out)


def vdot(x, y, *, device=None, out=None):
    return _collective("vdot", x, y, complex_domain=True, device=device, out=out)


def matmul(x, y, *, device=None, out=None):
    return _collective("matmul", x, y, complex_domain=True, device=device, out=out)
