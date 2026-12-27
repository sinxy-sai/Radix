# 0.5.0.dev22 多形状计算图与可复用执行计划

## 先建图，再执行

传入 `tensor.lazy` 创建的表达式时，归约、点积、矩阵向量乘法和矩阵乘法都可以延迟到同一张图里执行。只传普通数组时仍然立即求值。给运算指定 `out=` 或 `device=` 也会触发求值。要检查或复用整张图，把这两个参数传给 `tensor.plan`。

```python
import numpy as np
from radix import tensor as t

x = np.arange(1, 17, dtype="f4").reshape(4, 4)
u = t.lazy(x) + x
y = u @ u
row = y.sum(axis=1)
p = t.plan((y, row, t.dot(row, row)), device="cpu")
assert p.operations == ("add", "matmul", "sum", "dot")
assert p.output_shapes == ((4, 4), (4,), ())
assert len(p.inputs) == 1

matrix, sums, dot = p.execute()
np.testing.assert_equal(matrix, (x + x) @ (x + x))
np.testing.assert_equal(dot, sums @ sums)

out = np.empty_like(x)
q = p.bind(x[::-1], out=(out, None, None))
assert q()[0] is out
np.testing.assert_equal(out, (2*x[::-1]) @ (2*x[::-1]))
```

- `p.inputs` 按首次使用顺序列出绑定的输入。同一个可用寄存器表示的数组在不同计算精度下只占一个输入槽。类型提升由显式转换节点完成。标量常量也占输入槽。`p()` 读取当前数据。指定新输入时，按该顺序提供全部参数。形状、类型和执行设备固定，偏移、转置、负步长、零步长和输出布局可以变化。
- `p.bind(*inputs, out=...)` 生成共享原生程序的新绑定。原绑定仍然有效。`p.execute(*inputs, out=...)` 完成重绑定后直接执行。省略 `out` 沿用已绑定的目标，传入 `out=None` 请求新结果。多输出时传元组，元组内的 `None` 表示该项使用独立存储。
- 图的输出可以有不同形状和类型。形状错误、归约轴错误、目标重叠或设备不一致会在执行前报告。计算图保留借用的输入和已指定的输出，不持有上一次执行的中间结果。每次执行都会重新计算共享节点，一次执行内共享节点只计算一次。
- `sum/mean/prod/min/max/norm/all/any` 支持轴元组和 `keepdims`。`dot` 接受两个向量，`vdot` 在逻辑行主序上展开等长输入并共轭左端。`matvec` 支持实数矩阵和向量，`matmul` 支持实数和复数二维矩阵。`radix.complex` 的图入口也保留复数提升规则。

检查实数共轭点积时，用 `gpu.plan("tensor.vdot", a, b)` 查询保持实数的路径，也可以用 `gpu.explain("tensor.vdot", a.dtype, device=d)` 查询设备能力。`gpu.plan("complex.vdot", a, b)` 和原有的 `gpu.plan("vdot", a, b)` 都按复数接口的提升规则计算临时存储和回传量。

## 逻辑形状和物理布局

[计划器](../src/core/array/plan.cpp)从所有输出反向标记有效寄存器，再沿数据依赖推导各寄存器自己的形状。逐元素指令在使用输入时才进行广播。每个形状变化、归约或乘积形成独立的块，GPU 另按分量精度、指令数和参数预算拆分。块的局部寄存器编号、输入映射、输出和最后使用位置都在编译时确定。

| 计划字段 | 含义 |
| --- | --- |
| `shapes[i]`、`types[i]` | 寄存器 i 的逻辑形状与存储类型 |
| `output_shapes`、`outputs` | 按调用顺序列出的输出形状和寄存器编号，`shape` 指首个输出的形状 |
| `mappings[j][k]` | 第 j 条逐元素指令的第 k 个输入在稠密逻辑布局下的元素步长，零表示重复读取。归约和乘积使用各自的索引规则 |
| `blocks` | 指令范围、输入、输出、逻辑形状、执行路径、块内工作区和基础回传量。`release` 列出该块后可释放的跨块寄存器 |
| `temporary_bytes` | GPU 跨块数据、别名暂存和块内工作区的同时存活峰值。不含输入、最终输出、动态参数、池缓存和数据相关的重算 |
| `read_bytes` | GPU 正常执行所需的部分和及计数器回传。不含最终下载和异常复核。CPU 的两个 GPU 字节计数均为零 |

[CPU 执行器](../src/tensor/typed.cpp)把广播映射与本次借用的实际步长合并，逐元素块使用分块寄存器，跨块结果按自身形状分配。实数与复数归约、点积和矩阵乘法调用已有数值内核。复数范数把实部和虚部放入同一缩放归约。

[GPU 绑定层](../src/gpu/binding.cpp)决定输出是否需要暂存、选择静态或动态路径并生成归约布局。预览与执行读取同一份绑定。实际存储可以由最后一个指定目标提供。一个寄存器对应多个目标时，其余副本等所有输入读取完再写。普通中间结果在最后一次使用后归还设备池。

```python
import numpy as np
from radix import gpu, tensor as t

for d in gpu.devices():
    a = gpu.asarray(np.arange(32, dtype="f4"), device=d)
    p = t.plan(-t.lazy(a[:16]))
    np.testing.assert_equal(p(a[3:19]).numpy(), -np.arange(3, 19, dtype="f4"))
    np.testing.assert_equal(p(a[::-2]).numpy(), -np.arange(31, 0, -2, dtype="f4"))
    if d.fp64:
        x = gpu.asarray(np.array([1.5], "f4"), device=d)
        y = gpu.asarray(np.array([2.0], "f8"), device=d).broadcast_to((1024, 1024))
        q = t.plan((t.lazy(x) + x) + y)
        assert q.temporary_bytes == 4 + 8
        assert q.mappings[-1][0] == (0, 0)
        np.testing.assert_equal(q().numpy(), 5.0)
```

## 原生接口与内核缓存

C++ 的 [`tensor::Executable`](../include/radix/core/program.hpp)持有带类型程序和已编译的调度。CPU 使用 `tensor::execute(executable, inputs)`。GPU 使用 [`gpu::compile`](../include/radix/gpu.hpp)按具体设备校验能力及参数预算，随后调用 `gpu::evaluate_into`，或使用 `gpu::BoundPlan` 保存固定视图和输出决策。原生例子见 [CPU 测试](../tests/cpp/test_tensor.cpp)和[设备测试](../tests/cpp/test_devices.cpp)。

[动态内核](../src/gpu/codegen/kernel.hpp)把起点、长度、各轴大小、步长、分页起点和乘积尺寸写到独立参数缓冲区。每个 64 位值用两个 32 位字传递。负步长在验证视图边界后按无符号索引运算。内核缓存使用代码文本作键，改变同秩视图的偏移或步长无需单独编译。类型、秩、运算、归约线程组大小和计算算法仍可能产生不同代码。

每个动态内核为参数保留一个缓冲区，Metal 的 31 个位置可放 30 个数据缓冲区，其余设备按 63 个数据缓冲区拆块。CUDA 仍可使用适用于连续实数输入的静态 PTX。运行时编译和参数传输可分别用 `gpu.statistics` 的 `compilations` 和 `written_bytes` 观察。

## 分段精度复核

Metal 的实数、复数二范数在设备上按 2 的整数次幂缩放，补偿平方和并用平方残差修正平方根。这样在只支持单精度的设备上也可避免用最大分量作除数引入的舍入偏差。回归测试覆盖不同量级的勾股数组、反向视图、无穷、NaN 和零。

[设备提交](../src/gpu/collectives.cpp)按完整输出分量切分求和部分和，每页至多 8 MiB。同一分量的部分和分组和合并顺序不变。[复核层](../src/gpu/review.cpp)只对不能确认舍入的分量取回原始项。短行按批收集，长行按页读取。零步长轴只参与逻辑下标映射，读取时不展开重复项，精确累加时仍按原顺序逐项计算。

点积为每个操作数分配至多 4 MiB 的读取页。矩阵乘法按异常索引选取稀疏项或读取小矩阵，遇到重复布局或超出预算时，按最多 4,096 个待修正位置分批处理，每个位置分段读取对应的行和列。分页上限约束一次取回的原始项和部分和。输出、索引、累加器和精确重算的多次遍历仍需单独计量。

[回归用例](../tests/python/graphs/test_bindings.py)覆盖同一计划重新绑定、不同形状的多输出、无效乘法提前拒绝、异常复核、极小值和分页边界。用同一个 MPFR 参考值检查直接执行与计划执行时运行下列命令。

```sh
python -m accuracy.tensor --graphs --csv build/tensor-graphs.csv
```
