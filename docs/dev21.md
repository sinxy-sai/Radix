# 0.5.0.dev21 执行计划与精度复核

## 查看一张计算图

`tensor.plan` 读取表达式、输入布局和可选的输出目标。它只查询设备与构造执行计划，不上传输入、不编译内核。下面的例子在 CPU 上验证先舍入乘积再提升到双精度。

```python
import numpy as np
from radix import gpu, tensor as t

x = np.array([1 + 2**-23], dtype="f4")
y = np.array([1 - 2**-23], dtype="f4")
product = t.lazy(x) * y
roots = (product, product - np.float64(1))
info = t.plan(roots, device="cpu")
assert info.operations == ("multiply", "cast", "subtract")
a, b = t.evaluate(roots, device="cpu")
assert a[0] == 1 and b[0] == 0

for d in gpu.devices():
    v = gpu.asarray(np.arange(32, dtype="f4").reshape(4, 8), device=d)
    dst = gpu.empty((4, 4), dtype="f4", device=d)
    work = gpu.plan("matmul", v, v.T, out=dst.T)
    assert work.shape == (4, 4) and not work.staged
    assert t.matmul(v, v.T, out=dst.T).shape == work.shape
    if d.fp64:
        z = (t.lazy(v) + v) * v + v
        wide = (z + np.float64(.25)) * np.float64(.5)
        schedule = t.plan(wide)
        assert len(schedule.blocks) == 3
        assert schedule.peak_intermediates == 2
```

- `types` 按寄存器编号列出存储类型。`outputs` 保留调用方的输出顺序，同一编号可以出现多次。
- 每个块的 `begin` 和 `end` 表示半开指令区间。`inputs`、`outputs` 是跨块的寄存器编号。`release` 表示该块执行后可归还的中间结果。
- `peak_intermediates` 统计同时存活的跨块中间结果。`temporary_bytes` 估计设备上这些缓冲区和输出暂存的逻辑字节数，不含输入、最终输出、驱动缓存或 CPU 线程工作区。CPU 的该字段为 0。
- 同一次计划查询要求所有输出具有相同形状。不同形状的结果仍可用 `evaluate` 一起求值，各自规划，等全部输入读取完成后再写回。查询结果是当前布局的描述。求值时会重新验证形状、设备和写权限。
- 原始数组和表达式可作为同一组输出。CPU 单输出的部分重叠检查在规划和求值时使用相同规则。GPU 上重复请求同一寄存器时，最后一个目标决定内核的写入布局及后续块的读取布局，其他目标在所有块完成后复制。

## 从程序到执行块

[带类型的中间表示](../include/radix/core/program.hpp)为输入和每条指令的结果分配寄存器。C++ 的 `tensor::apply`、`tensor::execute` 和 [Python 图构造](../python/radix/_expression.py)共用签名规则。旧的同类型 `Program` 在入口转换为 `TypedProgram`。多输出、布尔条件、整数指数、复数分量和显式转换都保留自己的存储类型。宽整数作为缩放指数时在整数域内限制范围，普通显式转换遵循目标类型规则。

[计划器](../src/core/array/plan.cpp)从输出向前标记依赖，记录最后一次使用，跳过不可达的指令。再按拓扑顺序划分执行块。每块最多 256 条指令，外部输入和活跃输出合计最多 64 个缓冲区，Metal 为 31 个。Python 使用显式栈遍历，深度不受 Python 递归调用层数限制。

[CPU](../src/tensor/typed.cpp)按元素分片，各线程直接借用连续浮点输入并复用同类型的空闲缓冲区。多输出共享计算结果。掩码选择和指数运算直接读取对应类型的操作数，实数和复数算术继续使用[原有数学内核](../src/tensor/host/steps.hpp)。

[GPU](../src/gpu/execute.cpp)把同一分量精度的操作放在一个块中，跨精度转换单独提交。一个块内部的临时结果使用内核局部变量，跨块结果保留到最后一次读取，随后可由同一有序队列复用。不同输出共享输入时先校验别名。步长公因数可以证明奇偶交错列互不相交，无法排除重叠时仍保守暂存或拒绝写入。按需暂存保证先写出的结果不会覆盖后续块需要的原值。

## 查询设备与线性代数计划

`gpu.explain(name, dtype, device=d, layout="strided")` 返回支持状态、原因、实现、路径、缓冲区上限、指令上限、输入打包和基础回传方式。CUDA 的 `cuda_static` 表示具备加载静态 PTX 的条件。驱动若不接受该 PTX，实际提交会进入 NVRTC 路径。可用 `gpu.statistics(d).static_launches` 的增量核对。

`gpu.plan` 接收同设备、同类型且已经驻留的输入，支持 `sum`、`dot`、`vdot`、`matvec` 和 `matmul`。它与执行器共用[原生计划函数](../src/gpu/collectives.cpp)。`staged` 说明目标是否需要暂存，`algorithm` 区分部分和、行内积、分块矩阵等路径。`temporary_bytes` 和 `read_bytes` 是正常首轮提交的基础需求。实际重算量取决于数值，无法只凭形状推断。点积按主机标量完成最终舍入，矩阵乘法先读取异常计数，`sum` 读回有误差界的部分和。

Python 的 `vdot` 来自 `radix.complex`，实数输入先提升到对应精度的复数。计划计入两份转换缓冲、复数部分和及相应的内核路径，显式输出必须是复数标量。点积的设备输出经主机舍入后再上传，计划中标为 `staged`。

[乘积内核](../src/gpu/codegen/products.cpp)从逻辑下标映射到各自的原点与有符号步长，同一映射用于分块计算、复核、提取异常行列和写回修正值。反向切片、转置、广播、非零偏移和非连续输出均可直接使用。复数 `vdot` 按逻辑 C 顺序读取并对左输入取共轭。原位矩阵乘法如需覆盖仍在读取的输入，会暂存结果。

## 按需复核

[舍入判定](../src/core/numeric/accumulator.hpp)先检查误差区间能否确定结果。只有未能确定的输出分量才加入[复核列表](../src/gpu/review.cpp)。求和按逻辑行与实部、虚部收集原始项，索引作为数据传入，同一批共用一次收集提交。默认按 8 MiB 的原始项预算分批，单个分量的一整行超过预算时保留该行。主机按原顺序执行补偿或精确重算。矩阵稀疏复核读取必要行列，密集复核按逻辑视图读取。点积重算也遵从输入的逻辑顺序。

### 本机观测

以下是 Windows 上 RTX 4050 Laptop GPU 和 Radeon gfx1103 经 CUDA、HIP 和两套 OpenCL 入口得到的设备计数。区间不含为核验数值而进行的最终下载。计数用于验证执行路径，不代表耗时。

| 场景 | dev20 | dev21 |
| --- | ---: | ---: |
| 18 个逆序 FP32 元素，`((x+x)*x+x+0.25)*0.5`，末尾两个常量为 FP64 | 7 次提交，1 次复制 | 3 次提交，0 次复制 |
| 4 MiB 底层存储取 8 个 FP32 元素求和，有 1 个无穷值 | 回传 4,194,336 字节 | 回传 64 字节 |
| 4×8 的 `matmul(x, x.T, out=dst)` | 2 次复制 | 0 次复制 |
| 反向首行和正序首行点积 | 2 次复制 | 0 次复制 |
| 同一结果重复请求 65 次 | 拒绝 | 返回 65 个结果 |

## 验证方法

先在 dev20 环境保存快照。设备顺序、硬件和 NumPy 版本保持一致，在 dev21 环境执行后续检查。图对照按结果类型、形状和位模式逐项比对，数学误差另用 MPFR 和 MPC 检查。

```sh
python -m accuracy.graphs --save build/dev21/reference
python -m accuracy.graphs --check build/dev21/reference --batch 10
python -m pytest -q tests/python accuracy/test_check.py accuracy/test_extended.py
python accuracy/check.py --json build/dev21/accuracy.json
python accuracy/check.py --stress --samples 1024 --json build/dev21/stress.json
python -m accuracy.extended --samples 1024 --csv build/dev21/extended.csv
python -m accuracy.tensor --csv build/dev21/tensor.csv
```

[Python 回归](../tests/python/graphs/test_execution.py)覆盖精度转换、跨块复用、深图、多目标、复数异常分量、宽类型复制和驱动计数。[原生测试](../tests/cpp/test_devices.cpp)独立校验带类型的主机执行、不可达分支和 Metal 的参数预算。实际 Metal 编译与设备精度由 [Apple 任务](../.github/workflows/ci.yml)验证。
