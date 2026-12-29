"""Type-check this consumer against the installed wheel, without running it."""
import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from radix import __version__, core, gpu, linalg, tensor
from radix import arithmetic as ar, complex as cx, elementary as el


def scalars() -> None:
    assert_type(__version__, str)
    assert_type(ar.add(1, 2), float)
    assert_type(ar.multiply_add(1., 2., 3.), float)
    assert_type(ar.less(1., 2.), bool)
    assert_type(ar.logical_and(True, False), bool)
    assert_type(ar.divmod(-3.5, 1.5), tuple[float, float])
    assert_type(el.sin(0.5), float)
    assert_type(el.atan2(y=2., x=5.), float)
    assert_type(el.frexp(3.), tuple[float, int])
    assert_type(el.ldexp(1., exponent=-2), float)
    assert_type(cx.sin(2j), complex)
    assert_type(cx.abs(3 + 4j), float)
    assert_type(ar.BigInt("9223372036854775808") // 3, ar.BigInt)
    assert_type(ar.BigInt(-5) >> 2, ar.BigInt)
    assert_type(1 << ar.BigInt(129), ar.BigInt)
    assert_type(ar.FixedPoint.from_ratio(3, 2).rescale(8), ar.FixedPoint)


def arrays(x: NDArray[np.float64], y: NDArray[np.float64], dst: NDArray[np.float64]) -> None:
    assert_type(el.exp(x, out=dst), NDArray[np.float64])
    assert_type(ar.add(x, y, out=dst), NDArray[np.float64])
    assert_type(ar.where(ar.less(x, y), x, y, out=dst), NDArray[np.float64])
    assert_type(el.sincos(x, out=(y, dst)), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(linalg.sum(x), float)
    assert_type(linalg.mean(x), float)
    assert_type(linalg.dot(x, y), float)
    assert_type(linalg.norm(x), float)
    assert_type(linalg.lu_factor([[1.]]), linalg.LUFactor)
    assert_type(linalg.det([[1.]]), float)
    assert_type(linalg.slogdet([[1.]]), tuple[int, float])
    assert_type(linalg.matrix_rank([[1.]]), int)
    scalar: NDArray[np.float64] = np.empty((), dtype=np.float64)
    assert_type(linalg.dot(x, y, out=scalar), NDArray[np.float64])


def matrices(a: NDArray[np.float64], x: NDArray[np.float64], dst: NDArray[np.float64],
             v: NDArray[np.float64]) -> None:
    assert_type(linalg.matmul(a, a, out=dst), NDArray[np.float64])
    assert_type(linalg.matvec(a=a, x=x, out=v), NDArray[np.float64])
    assert_type(linalg.vecmat(x=x, a=a, out=v), NDArray[np.float64])
    assert_type(linalg.matmul(a, a), NDArray[np.float32] | NDArray[np.float64])
    assert_type(linalg.solve(a, x), NDArray[np.float32] | NDArray[np.float64])
    assert_type(linalg.lu_factor(a).solve(x), NDArray[np.float32] | NDArray[np.float64])


def deferred(x: NDArray[np.float32], d: gpu.Device) -> None:
    expr = el.sin(tensor.lazy(x))
    assert_type(expr, tensor.Expression)
    assert_type(ar.add(x, expr), tensor.Expression)
    assert_type(linalg.dot(expr, x), tensor.Expression)
    assert_type(tensor.plan(expr), tensor.ExecutionPlan)
    with core.execution(device=d):
        a = gpu.asarray(x)
    assert_type(a, gpu.Array)
    assert_type(el.sqrt(a), gpu.Array)
    assert_type(el.log(x, out=a, device=d), gpu.Array)
    assert_type(gpu.explain("exp", device=d), gpu.Capability)


def destinations(x: NDArray[np.float64], dst: NDArray[np.float64], d: gpu.Device) -> None:
    expr = tensor.lazy(x)
    p = tensor.plan(expr + 1.)
    assert_type(expr.astype(np.float64), tensor.Expression)
    assert_type(core.astype(expr, np.float64), tensor.Expression)
    assert_type(expr.eval(out=dst), NDArray[np.float64])
    assert_type(tensor.evaluate(expr, out=dst), NDArray[np.float64])
    pair = (x, dst)
    assert_type(tensor.evaluate((expr, expr), out=pair), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(p.output_shapes, tuple[tuple[int, ...], ...])
    assert_type(p.bind(x), tensor.ExecutionPlan)
    assert_type(p(out=dst), NDArray[np.float64])
    assert_type(p.execute(x, out=dst), NDArray[np.float64])
    a = gpu.asarray(x, device=d)
    assert_type(a[::2], gpu.Array)
    assert_type(a.reshape(1, -1).T, gpu.Array)
    assert_type(a.astype(np.float64), gpu.Array)
    assert_type(core.astype(a, np.float64), gpu.Array)
    assert_type(tensor.evaluate(expr, out=a, device=d), gpu.Array)
    assert_type(gpu.plan("sum", a).resources.review_bytes, int)
    assert_type(core.precision("f8").digits, int)
    assert_type(core.can_cast("f4", "f8"), bool)
