# 0.5.0.dev20 执行架构

## 从运算表到内核

[运算表](../include/radix/core/program.hpp)为 75 个逐元素运算提供唯一的指令编号，记录参数个数、数域、结果规则、CPU 分派组、公开模块和设备函数符号。原来的 27 个实数向量入口仍由 [CPU 分派策略](../src/backend/registry.cpp)选择指令集。C++ 的 `tensor::apply` 和 Python 的 `Expression` 调用同一套 `resolve` 规则。

`TypedProgram` 的输入、指令和输出都用寄存器编号关联。输入先编号，后续指令只能引用已定义的寄存器。每条指令声明计算类型，结果类型由签名推导。`isfinite` 产生布尔值，`frexp` 的指数为 `int32`，复数的实部和虚部保留原分量精度。类型转换可以作为独立指令出现。C++ 同类型程序里的 `ldexp` 指数在转为 `int32` 前先限制在 ±4096 以内，防止宽整数或经浮点舍入的指数改变溢出方向。普通显式转换保留原有规则。一个程序最多有 64 个输入、256 条指令和 64 个输出。Metal 每次提交的输入与输出合计最多 31 个缓冲区。

`gpu.explain` 接受运算名或带模块名的公开入口。它报告支持状态、原因、默认返回位置、实现类别和复核方式。公开模块先检查自己的输入域。通用 `abs` 在复数上解析为 `magnitude`，`arithmetic.abs` 只接受实数。设备条件由[原生能力查询](../src/backend/execute.cpp)检查，执行前再次校验。查询本身不会编译设备内核。

## 原生视图和多输出

`gpu::View` 持有共享分配、形状、带符号的元素步长、原点和写权限。Python 的 `strides` 仍以字节为单位。构造时校验整个访问范围，写视图必须没有内部重叠。转置、反向和广播输入可直接参与逐元素程序与按轴归约。

```python
import numpy as np
from radix import arithmetic as ar, elementary as el, gpu, tensor as t

d = gpu.devices()[0]
x = gpu.asarray(np.arange(12, dtype="f4").reshape(3, 4), device=d)
dst = gpu.empty((3, 4), "f4", device=d).T
a = t.lazy(x[::-1].T)
clean = t.where(ar.isfinite(a), a, np.float32(0))
mantissa, exponent = el.frexp(clean)
before = gpu.statistics(d)
restored, powers = t.evaluate((el.ldexp(mantissa, exponent), exponent), out=(dst, None))
after = gpu.statistics(d)
assert restored is dst and powers.dtype == np.int32
assert after.launches - before.launches == 1
assert after.copies == before.copies
np.testing.assert_array_equal(restored.numpy(), x.numpy()[::-1].T)
```

逐元素程序先读入操作数，算完全部寄存器再写回。同一子表达式在多个精度下使用时，先共享原精度结果，再显式转换。分开求值的多输出图若直接返回借用的输入，会在写回其他重叠目标前保存其原值，包括对应目标为 `None` 的情形。同一布局的原位运算可直接写回。输入和输出可能部分重叠时先暂存，多个目标的地址范围可能重叠时拒绝执行。判断按地址区间保守处理，因此同一分配内的奇偶交错目标也可能被拒绝。只读广播视图不能作为目标。

同形状、同分量精度的 GPU 多输出图共享一次提交。跨 FP32 和 FP64 的图按寄存器顺序在设备上分段执行，保留每次转换前的舍入。`multiply_add(x, y, z)` 先统一三个值的精度，再分别舍入乘积和加法。`x*y+z` 先按 `x` 和 `y` 的类型舍入乘积，`fma` 只舍入一次。CPU 的向量执行器继续使用同精度块。点积和矩阵乘法仍需连续输入，遇到切片会在设备上打包。

## 提交和主机复核

[设备执行](../src/backend/device.cpp)生成部分和、误差界及异常索引。[主机复核](../src/backend/review.cpp)合并部分和，只有在无法确定舍入或出现异常时才取回原始项。矩阵乘法先在设备上筛选，仍需修正的元素按密度选择只回传相关行列或回传原矩阵。原有补偿公式、下溢判定和高精度重算保留。布尔 `all` 和 `any` 直接读取掩码。

`gpu.statistics(d)` 返回该驱动入口的累计计数。`launches` 包括静态与动态提交，`static_launches` 是其中的静态提交。`compilations` 记录运行时编译，`synchronizations` 记录显式同步、模块淘汰同步和 Metal 等待。`copies` 记录视图复制，`read_bytes` 和 `written_bytes` 为驱动读写字节数。`host_reviews` 记录主机合并或修正的调用次数，`replayed` 记录重新读取原始项计算的输出分量数。计数器是设备级的，其他线程也会改变它们。

在本地 NVIDIA CUDA、AMD HIP 和两套 OpenCL 入口上，使用 3×4 的 FP32 驻留数组，取得以下结果。统计区间结束后再下载核对数值。

| 调用 | 内核提交 | 设备复制 | 回传字节 | 主机复核 |
| --- | ---: | ---: | ---: | ---: |
| `add(x,x,out=dst)` | 1 | 0 | 0 | 0 |
| `add(x.T,x.T,out=dst_t)` | 1 | 0 | 0 | 0 |
| 融合 `where(isfinite(x),x,np.float32(0))` | 1 | 0 | 0 | 0 |
| 融合 `sincos(x)` | 1 | 0 | 0 | 0 |
| `sum(x,axis=1,out=dst)` | 1 | 0 | 96 | 1 |

最后一行的 96 字节包含三组各四个 FP64 分量。最终三个 FP32 值再上传到目标。统计没有测量吞吐量。

## CUDA 和其他设备语言

[静态内核](../src/backend/cuda/static.cu)覆盖连续同形状的 FP32 和 FP64 四则运算、乘后加、显式 FMA 和实数点积。`nvcc` 在构建时生成 `compute_75` PTX，加载时由 NVIDIA 驱动生成目标设备代码。复杂图、一般步长、复数和分块矩阵乘法等使用 NVRTC。两条路径都禁用隐式乘加收缩和次正规数清零。驱动加载静态模块后单独保存它，避免占用动态模块缓存。

- `-DRADIX_CUDA_STATIC=AUTO` 默认探测 `nvcc`。没有工具链或无法生成 PTX 时仍可构建 NVRTC 路径。
- `-DRADIX_CUDA_STATIC=ON` 要求成功生成 PTX，适合检查静态构建。
- `-DRADIX_CUDA_STATIC=OFF` 用于构建纯 NVRTC 版本。

两种构建都要求运行时能加载 CUDA Driver 和 NVRTC。计算能力低于 7.5 或驱动无法加载相应 PTX 版本时，使用动态路径。已经提交的内核若执行失败，错误直接返回。其他后端各有自己的[语言适配器](architecture.md#cuda-内核如何编译)。

## 复查精度

在同一主机、同一设备顺序和 NumPy 版本下，分别用安装了 dev19 与 dev20 的 Python 环境运行[逐位对照](../accuracy/graphs.py)。保留两份环境并使用 dev20 仓库中的脚本。首条命令使用 dev19 环境，后续命令使用 dev20 环境。参考快照仅用于版本间回归检查，数学精度另外用 MPFR 和 MPC 校验。

```sh
python -m accuracy.graphs --save build/dev20/reference
python -m accuracy.graphs --check build/dev20/reference --batch 10
python -m pytest -q tests/python accuracy/test_check.py accuracy/test_extended.py
python accuracy/check.py --json build/dev20/accuracy.json
python accuracy/check.py --stress --samples 1024 --json build/dev20/stress.json
python -m accuracy.extended --samples 1024 --csv build/dev20/extended.csv
python -m accuracy.tensor --csv build/dev20/tensor.csv
```

本地环境为 Windows x64、MSVC 19.44、CPython 3.12、RTX 4050 Laptop 和 Radeon 集成显卡。CUDA 12.1 与主机编译器版本不匹配，本地仅在生成设备 PTX 时显式允许该组合。仓库默认配置保留工具链检查。另构建了关闭静态 CUDA 的版本验证 NVRTC。

- dev19 与 dev20 的原生 CPU 工具对照 542,086 个样本，变化数为零。MPFR 常规集 296,786 个样本、压力集 47,104 个样本，最大误差均为 0 ULP。
- CPU、CUDA、HIP 和两个 OpenCL 入口各核对 54,778 个结果，合计 273,890 个结果，与 dev19 的逐位对照未发现变化。
- 320 行 MPFR/MPC 扩展记录与 [dev19](accuracy-dev19.csv) 逐行一致。112,640 个实数样本最大误差为 2 ULP。216,090 个复数样本按 `abs_error / (eps * max(1, abs(ref)))` 计算，最大值约为 3.1124。
- 96 行[张量记录](accuracy-tensor-dev19.csv)与 dev19 一致。GPU 求和、点积、矩阵向量乘法和矩阵乘法共核对 14,704 个实数分量，均匹配 MPFR，包括零的符号。复数的实部和虚部分别计算。
- Apple CI 继续要求可用的 Metal 设备，运行寄存器、布局、数学函数和张量精度检查。本地 Windows 验证不包含 Metal 设备执行。
