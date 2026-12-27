"""Device reductions over scaled values, shared pages and signed strides."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from radix import complex as cx, gpu, linalg, tensor


devices = pytest.mark.parametrize("device", gpu.devices(),
                                  ids=lambda d: getattr(d, "backend", None))


@devices
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled_norm_residuals(device, dtype):
    if dtype is np.float64 and not device.fp64:
        pytest.skip("requires binary64")
    f = np.finfo(dtype)
    rng = np.random.default_rng(453)
    # One large square followed by many terms individually smaller than
    # half its ulp. Reversing the order must not lose their combined mass.
    x = rng.uniform(-1, 1, (20, 4097)).astype(dtype)
    x[0, 0], x[0, 1:] = 1, np.ldexp(dtype(1), -(f.nmant // 2 + 1))
    with np.errstate(under="ignore"):
        x[1:] = np.ldexp(x[1:], np.linspace(f.minexp - f.nmant, f.maxexp - 8, 19,
                                            dtype=np.int32)[:, None])
    x[2, :3] = [f.max, f.tiny, f.smallest_subnormal]
    ref = np.asarray([linalg.norm(row, device="cpu") for row in x], dtype=dtype)
    a = gpu.asarray(x, device=device)
    for view in (a, a[:, ::-1]):
        y = tensor.plan(tensor.lazy(view).norm(1))().numpy()
        np.testing.assert_array_max_ulp(y, ref, maxulp=1)


@devices
def test_joint_broadcast_replay(device):
    if not device.fp64:
        pytest.skip("exact binary64 underflow case")
    # Individually every product would round to zero. The exact sum has
    # an odd number of half-subnormals and rounds upward to an even value.
    n = 4099
    u = np.finfo("f8").smallest_subnormal
    x = gpu.asarray(np.array([u]), device=device)
    y = gpu.asarray(np.array([.5]), device=device)
    a, b = x.broadcast_to((9, n)), y.broadcast_to((n, 7))
    plan = tensor.plan(tensor.lazy(a) @ b)
    for sign in (1, -1):
        x[0] = sign * u
        expected = sign * u * ((n+1)//2)
        np.testing.assert_equal(plan().numpy(), expected)
        assert linalg.dot(a[0], b[:, 0]) == expected
    # vdot flattens both sides. Only matching broadcast axes can be
    # factored out. The cross terms have opposite signs after conjugation.
    z = gpu.asarray(np.array([[complex(u, u), complex(2*u, -u)]], "c16"), device=device)
    v = gpu.asarray(np.array([[.5j, .5]], "c16"), device=device)
    zh, vh = z.broadcast_to((n, 2)), v.broadcast_to((n, 2))
    assert cx.vdot(zh, vh) == complex(6148 * u, n * u)
    assert cx.vdot(zh, vh.T) == cx.vdot(zh.numpy(), vh.T.numpy(), device="cpu")


@devices
def test_repeated_inner_sum_single_rounding(device):
    f = np.finfo("f4")
    data = np.array([1., f.eps/2, f.smallest_subnormal], "f4")
    v = gpu.asarray(data, device=device)
    n = 4096
    view = v[::-1].broadcast_to((3, n, 3))
    p = tensor.plan(tensor.lazy(view).sum((1, 2)))
    for sign in (1, -1):
        v[2] = sign * f.smallest_subnormal
        value = p()
        expected = n * (1 + f.eps if sign > 0 else 1.)
        np.testing.assert_equal(value.numpy(), np.float32(expected))


@devices
def test_bound_kernel_parameters(device):
    # Replaying one binding retains the layout, never its values or outputs.
    data = np.arange(17 * 19, dtype="f4").reshape(17, 19)
    x = gpu.asarray(data, device=device)
    before = gpu.statistics(device)
    a = tensor.lazy(x[:, 17:0:-2])
    plan = tensor.plan(a*a - a)
    assert gpu.statistics(device) == before
    original = plan()
    r = data[:, 17:0:-2].copy()
    after = gpu.statistics(device)
    assert after.parameter_bytes > before.parameter_bytes
    assert after.parameter_bytes - before.parameter_bytes == after.written_bytes - before.written_bytes
    x[0, 17] = np.float32(-5)
    data[0, 17] = -5
    before = gpu.statistics(device)
    updated = plan()
    after = gpu.statistics(device)
    assert after.launches > before.launches
    assert after.compilations == before.compilations
    assert after.written_bytes == before.written_bytes
    np.testing.assert_equal(original.numpy(), r*r - r)
    r = data[:, 17:0:-2]
    np.testing.assert_equal(updated.numpy(), r*r - r)

    shifted = plan.bind(x[:, 1:10])
    before = gpu.statistics(device)
    new = shifted()
    after = gpu.statistics(device)
    assert after.parameter_bytes > before.parameter_bytes
    r = data[:, 1:10]
    np.testing.assert_equal(new.numpy(), r*r - r)
    shifted()
    plan()
    assert gpu.statistics(device).parameter_bytes == after.parameter_bytes


@devices
def test_concurrent_parameter_preparation(device):
    data = np.arange(513, dtype="f4")
    x = gpu.asarray(data, device=device)
    a = tensor.lazy(x[::-1])
    plan = tensor.plan(a*a + a)
    # Measure one first-use parameter upload, then race the same fresh
    # binding from several threads. Each result owns its allocation.
    before = gpu.statistics(device)
    plan()
    size = gpu.statistics(device).parameter_bytes - before.parameter_bytes
    assert size > 0
    fresh = plan.bind()
    before = gpu.statistics(device)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: fresh(), range(8)))
    after = gpu.statistics(device)
    assert after.parameter_bytes - before.parameter_bytes == size
    assert after.launches - before.launches == 8
    results[0][0] = np.float32(-1)
    for y in results[1:]:
        np.testing.assert_equal(y.numpy(), (data*data + data)[::-1])


@devices
def test_collective_parameters_survive_clear_cache(device):
    x = gpu.asarray(np.arange(1, 65, dtype="f4").reshape(8, 8), device=device)
    mask = gpu.asarray(np.ones((8, 8), dtype="bool"), device=device)
    a = tensor.lazy(x[:, ::-1])
    plan = tensor.plan((a.sum(1), a.norm(0), a @ a, tensor.lazy(mask[::-1]).all(1)))
    first = plan()
    gpu.clear_cache(device)
    before = gpu.statistics(device)
    second = plan()
    after = gpu.statistics(device)
    assert after.parameter_bytes == before.parameter_bytes
    assert after.launches >= before.launches + 4
    for u, v in zip(first, second, strict=True):
        np.testing.assert_equal(u.numpy(), v.numpy())
