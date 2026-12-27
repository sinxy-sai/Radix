# dev23 执行计划、物理视图与资源生命周期

沿用 [dev22 的带类型计算图](dev22.md)。本版让直接调用、计划执行和驻留数组的工作量查询使用同一份原生调度与绑定规则。下面的例子可以在 CPU 上运行，检测到对应能力时也检查 GPU 路径。

## 逻辑形状与存储

```python
import numpy as np
from radix import gpu, tensor as t

small = np.array([3], "f4")
a = np.broadcast_to(small, (1024, 1024))
b = np.array([2], "f8")
p = t.plan(t.lazy(a) + b, device="cpu")
assert p.shapes[0] == (1024, 1024)
assert p.storage_shapes[0] == (1, 1)
np.testing.assert_equal(p(), 5)

for d in gpu.devices():
    if not d.fp64:
        continue
    x = gpu.asarray(a, device=d)
    assert x.nbytes == 4 << 20 and x.storage_bytes == 4
    q = t.plan(t.lazy(x) + b)
    assert q.blocks[0].storage_shape == (1, 1)
    assert q.temporary_bytes == 8
    np.testing.assert_equal(q().numpy(), 5)

    dense = np.arange(a.size, dtype="f4").reshape(a.shape)
    rebound = q.bind(gpu.asarray(dense, device=d)[:, ::-1], b)
    assert rebound.temporary_bytes == 8 << 20
    np.testing.assert_equal(rebound().numpy(), dense[:, ::-1] + 2)
```

- `shapes` 和 `mappings` 描述逻辑坐标。每次绑定输入时，[存储映射](../src/core/array/plan.cpp)用实际步长推导物理迭代范围。非空输入中，步长为零的轴只需保存一个位置。每个逐元素块只有在所有输入都沿某轴重复且没有直接导出结果时，才会缩小这一轴。
- `storage_shapes` 描述输入和跨块寄存器的存储形状。块内融合的寄存器无需单独分配数组。切片可能只借用更大存储的一部分。`gpu.Array.nbytes` 是逻辑数据大小，`storage_bytes` 是所持有的底层分配大小。
- 上传或转换广播视图会保留重复轴，返回的广播视图只读。需要独立可写的密集数组时使用 `copy()`。显式输出必须完整写入。空数组不读取任何元素。
- 计划保留输入和显式输出，后续执行会读到数据修改。类型、形状和布局会被复查。应使用 `bind` 替换步长或起点发生变化的视图。

## 调度与资源

`operations` 使用原始指令编号。`Block.begin` 与 `end` 是调度顺序中的半开区间，`instructions` 给出这个块包含的原始指令编号。就绪队列优先选取当前形状与精度域内的独立指令。归约、乘积及跨精度转换保留必要的边界。不会重写浮点运算的结合顺序，也不会改变公开输出次序。该规则不保证最少的内核数量或最低的耗时。

| 字段 | 统计范围 |
| --- | --- |
| `block.storage_shape` | 当前块实际计算的输出范围 |
| `block.release` | 本块消费后可以释放的中间寄存器 |
| `resources.intermediate_bytes` | CPU 或 GPU 跨块临时数组同时存活的最大字节数 |
| `resources.upload_bytes` | 预期的主机输入上传量，按转换后的存储类型和压缩后的输入形状计算 |
| `resources.writeback_bytes` | 主机完成求和或内积后交付设备消费者的有效数据量 |
| `resources.download_bytes` | 需要从设备下载的最终主机结果 |
| `resources.review_bytes` 或 `read_bytes` | 常规部分和与计数器的回传量 |
| `temporary_bytes` | GPU 的跨块临时值、输出别名暂存和块内工作区的同时存活峰值 |

各项有重叠，不能直接累加为程序峰值内存。计数不含主机类型整理、CPU 线程私有工作区、驱动元数据、池缓存及数据相关的精确重算。运行时的实际传输可通过两次 `gpu.statistics(d)` 的计数差获得。

## 输出交付和精度复核

```python
for d in gpu.devices():
    x = gpu.asarray(np.ones((4096, 1), "f4"), device=d)
    s = t.lazy(x).sum(1)
    dst = np.empty(4096, "f4")
    p = t.plan(s, out=dst)
    assert p.output_locations == ("host",)
    assert p.resources.writeback_bytes == p.resources.download_bytes == 0
    assert p() is dst
    np.testing.assert_equal(dst, 1)

    q = t.plan((s, s + s), out=(dst, None))
    assert q.output_locations == ("host", "device")
    assert q.resources.writeback_bytes == dst.nbytes
    assert q.resources.download_bytes == 0
    host, resident = q()
    assert host is dst
    np.testing.assert_equal(resident.numpy(), 2)
```

`host` 表示结果已在主机生成，`device` 表示交付设备视图，`download` 表示先生成设备结果再下载。求和与实数或复数内积在主机完成舍入。单独的主机输出无须回传设备。如果下游仍使用该结果，只写回一次，并按最后消费位置释放存储。C++ 的 `gpu::BoundPlan::run_mixed` 接受与输出逐一对应的字节区间，调用者负责在执行期间保持目标存储有效。普通驻留输出继续使用 `run`。

[精度复核](../src/gpu/review.cpp)在同一次运算内共享重复行、列的原始数据页。每个缓存只服务一个输入和固定内部布局，按起点、分量和页偏移查找。求和最多保留 8 MiB 原始项，乘积每侧最多保留 4 MiB，每个缓存最多 4,096 项。预算用尽可以重新读取。逻辑重复次数、复数分量顺序和每个结果的舍入判定独立保留。缓存随操作结束销毁。

## 直接调用和能力查询

- `tensor`、`linalg`、`complex` 的 Python 归约与乘积入口统一通过 [tensor.py](../python/radix/tensor.py) 创建带类型操作。输入中有表达式且未指定设备或输出时继续延迟求值。普通数组直接执行。立即求值的向量内积和归约默认返回主机值，延迟计划默认保留驻留输入的设备位置。
- `gpu.explain` 只用名称、类型与布局类别判断能力。提供具体数组后，`gpu.plan` 绑定同一个执行计划，可检查实际路径、工作区、结果位置和传输量。两者不提交内核。建议使用 `tensor.vdot` 或 `complex.vdot` 明确提升规则。重复使用一个对象时可共享一次转换，独立输入槽保留各自的转换。
- CPU 的 [ArrayView 线性代数](../src/linalg/views.cpp)支持转置、负步长和零步长。密集输入仍可进入原有数值内核。非连续输入直接读取原始项，必要时按同样的索引顺序做精确复核。NumPy 通过所有权胶囊保留 C++ 数组，切片可独立于计划存活。
- 不支持的复数极值与复数 `matvec` 在建图阶段抛出 `TypeError`。输出类型错误和形状错误分别报告 `TypeError` 与 `ShapeError`。

[Python 回归用例](../tests/python/graphs/test_transfers.py) · [原生图测试](../tests/cpp/test_tensor.cpp) · [设备测试](../tests/cpp/test_devices.cpp)
