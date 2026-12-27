"""Run the same graph on NumPy storage or on each enumerated device."""
import pytest

from radix import gpu

devices = gpu.devices()
on_device = pytest.mark.parametrize("d", devices, ids=lambda d: getattr(d, "backend", None))
on_backend = pytest.mark.parametrize("d", ["cpu", *devices], ids=lambda d: getattr(d, "backend", "cpu"))


def array(x, d):
    return x if d == "cpu" else gpu.asarray(x, device=d)


def host(x):
    return x.numpy() if isinstance(x, gpu.Array) else x
