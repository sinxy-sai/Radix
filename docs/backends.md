# 执行后端

Radix 默认在 CPU 运行。选择设备会改变表达式和支持该选项的运算的执行位置。未安装 GPU 驱动或运行时编译器时，可以继续使用 CPU。

## 设备选择

```python
import numpy as np
from radix import core, elementary, gpu, tensor

x = np.linspace(0.1, 1, 256, dtype=np.float32).reshape(16, 16)
for d in gpu.devices():
    print(d.index, d.backend, d.name, d.fp64)
    with core.execution(device=d):
        a = gpu.asarray(x)
        b = (np.sin(a) + a * a).eval()
        c = b @ a
        rows = c.sum(axis=1)
        host = c.numpy()
        np.testing.assert_allclose(host, (np.sin(x) + x * x) @ x, rtol=2e-5)
```

- `gpu.devices()` 返回只读的 `Device` 对象组成的元组。可将对象直接传给 `device=`，或用 `d.index` 获取全局编号。`gpu:0` 指全局编号 0。分别使用 `cuda:0`、`hip:0`、`opencl:0`、`metal:0` 选择某种驱动下的第一台设备。单独写后端名也会选择第一台。不同驱动可能列出同一块物理卡，显存不能直接混用。
- `gpu.backend_status()` 提供构建状态、设备数量和发现失败的原因。`d.supports("sin", np.float32)` 和 `gpu.explain("divide", np.float32, device=d, layout="strided")` 查询运算、计算类型和布局是否支持。查询不触发内核编译。运行时错误由实际调用报告。
- `gpu.asarray(x, device=d)` 接受设备描述、编号或名称。驻留输入的安全提升和实数转复数由设备内核执行。基本切片、转置、只读广播和连续数组的 `reshape` 共享分配。`contiguous()` 在需要时按逻辑顺序在原设备上复制。跨设备搬运需要显式下载再上传。
- 主机输入在显式设备作用域内默认返回主机结果。含驻留输入的表达式、初等函数和矩阵乘法默认返回驻留数组。传入 NumPy `out=` 或调用 `.numpy()` 可取得主机结果。归约和向量点积默认返回主机结果。逐元素操作、归约、点积、矩阵向量乘法和二维矩阵乘法均接受可写的同设备 `out=`。`gpu.synchronize(d)` 等待已提交的工作。
- `tensor.lazy`、`tensor.fuse` 和 NumPy 的对应 ufunc 可以组合成一份程序。先组图再调用一次 `.eval()` 可以复用中间寄存器。不同精度的子表达式在提升前完成舍入。
- 同一进程内，每个设备最多缓存 64 份运行时编译结果。缓存满后优先替换最久没有使用的程序。首次执行和生成代码的变化可能触发编译。形状、步长或偏移的变化如果只影响参数区，就可以直接复用编译结果。计时时应分开报告编译、数据传输与重复执行，等待队列完成。

`gpu.statistics(d)` 提供累计的内核提交、静态提交、运行时编译、显式同步、设备复制、主机传输字节数及复核计数。`parameter_bytes` 是 `written_bytes` 中用于形状、步长和偏移等内核参数的部分。`gpu.explain` 的 `implementation` 区分内置函数、运算符和库内实现，`review` 表示主机合并或条件复核。可用 `tensor.plan` 查询分块与临时存储，用 `gpu.plan` 查询驻留数组求和、点积和矩阵乘法的资源需求。详见[可复用计划和分段复核](dev22.md)及[物理映射和输出位置](dev23.md)。`Array.nbytes` 按逻辑形状计算，`Array.storage_bytes` 给出底层分配大小。

## 设备内存池

每个设备编号对应一个独立的池。数组、共享形状视图和临时缓冲区都按字节数精确复用。只有最后一个引用释放后，分配才可在同一有序队列中复用。池不跨驱动共享显存。默认最多缓存 64 块，上限取设备报告容量的 1/16 和 256 MiB 中较小者。新分配失败时会释放空闲缓存后重试一次。

```python
from radix import gpu

for device in gpu.devices():
    stats = gpu.pool_info(device)
    print(stats.cached_bytes, stats.limit_bytes, stats.hits, stats.misses)
    gpu.set_cache_limit(64 << 20, device)
    gpu.clear_cache(device)
    gpu.set_cache_limit(stats.limit_bytes, device)
```

Windows 上，Python 退出时会在卸载驱动前清空空闲块，并关闭各设备的缓冲区缓存。此后才释放的数组会直接归还显存。只用 CPU 的进程不会为清理缓存而探测设备。

设为 0 可关闭缓存。上限仅约束空闲块，清缓存不影响存活的数组、形状视图、绑定计划持有的参数和已编译内核。命中与未命中次数按设备自初始化起累计。C++ 对应 `gpu::pool_info(device)`、`gpu::set_cache_limit(device, bytes)` 和 `gpu::clear_cache(device)`。

`tensor.plan` 在首次执行时为每个需要生成代码的块保留一份源码和只读设备参数。重复运行复用参数，输入内容和输出缓冲区按次获取。多个线程可以共享同一份已绑定计划，写同一个 `out` 时仍需调用方同步。`plan.bind(...)` 产生独立绑定。大归约首块后的偏移和异常复核的索引随执行变化，按需传入。下面的命令在同一批输入上比较 CPU、GPU 驻留和主机往返三条路径。

```sh
python -m benchmarks.device_plans --modes cpu resident host --sizes 64 256 --rounds 9 --batch 32 --csv build/plans.csv
python -m benchmarks.device_plans --complex multiply divide exp log pow --modes cpu resident host --sizes 64 256 --rounds 9 --batch 32 --csv build/complex-plans.csv
```

每个计划先执行两次并核对结果。每轮结束时同步设备，以每次调用的中位时间和平均传输字节数写入 CSV。计时内发生编译会报错。单独用于核对结果的下载不计入 `read_bytes`。驻留模式仍可能为归约合并或精度复核传输数据，需同时查看 `written_bytes`、`parameter_bytes` 和 `read_bytes`。省略 `--modes` 时只测驻留路径。

## 原生接口

```cpp
#include <radix/tensor.hpp>

radix::Array<float> run(const radix::Array<float>& a, int device) {
    return radix::tensor::execute(a * a + 1.f, {.device = device});
}
```

`device=-1` 表示 CPU。设备编号来自 `radix::gpu::devices()`。上述接口接收主机视图并返回主机数组。希望保持驻留时，使用 `radix::gpu::Array`、`gpu::evaluate`、`gpu::matmul` 和 `gpu::sum`。仅依赖 Core 的代码仍可使用成本较低的内联 `expr.eval()`。通用执行器和直接内联求值共用同一份 C++ 节点定义。

C++ 可引入 [gpu.hpp](../include/radix/gpu.hpp)，或分别引入 [设备与状态](../include/radix/gpu/device.hpp)、[数组与视图](../include/radix/gpu/array.hpp)、[归约和矩阵运算](../include/radix/gpu/operations.hpp)、[执行计划](../include/radix/gpu/plan.hpp)。带步长的复制使用 `gpu::copy_into(src, dst)`，两个 `gpu::View` 各自描述形状、起点与步长。存在重叠时通过临时存储完成复制。

全部输入已绑定到设备时，`gpu::BoundPlan::run()` 可以省略实参。它复用已验证的形状和步长，每次重新读取数据。未指定目标的设备结果单独分配。需要上传输入的混合计划须传入完整的 `View` 列表。`run_mixed` 的主机结果缓冲区应分别满足字节数要求且互不重叠，参数不合法时在执行前报错。

[程序校验](../src/core/array/program.cpp)要求指令只引用已定义的寄存器。[执行计划](dev22.md)按每块最多 256 条指令拆图。动态内核保留一个缓冲区传递偏移、步长和长度等运行期参数。Metal 允许 30 个输入输出缓冲区，其余设备按 63 个拆块。[代码生成器](../src/gpu/codegen/program.cpp)单独生成内核文本和参数，缓存键仅使用内核文本。

## 覆盖范围

| 路径 | 计算能力及限制 |
| --- | --- |
| CPU | 保留标量、AVX2、FMA3、AVX-512 和 VNNI。可用 `core.kernel_for` 查询具体运算的分派 |
| AArch64 NEON、Linux SVE | FP32 和 FP64 的加、减、乘、除、乘后加、绝对值、向上取整、向下取整、截断、半整数远离零取整及开方。其余运算继续使用已支持的通用内核 |
| GPU 实数 | 四则、乘后加、显式 FMA、取整、余数、极值、比较、掩码、条件选择和 [实数初等函数](dev19.md)。设备缺少可正确舍入的 FP32 除法时，实数 FP32 除法请求报错 |
| GPU 复数 | 四则、取负、实部、虚部、共轭、模、相角、开方、幂、指数、对数、三角、双曲及其反函数、点积、共轭点积、矩阵向量乘法和矩阵乘法 |
| GPU 归约与线性代数 | 任意轴 `sum/mean/prod/norm`、实数 `min/max`、掩码 `all/any`、实数与复数内积、矩阵向量乘法和二维矩阵乘法。矩阵乘法暂不支持批量维度 |
| CPU 专用 | 大整数、定点数、自定义折叠，以及 [LU、Cholesky、QR、SVD、求解与最小二乘](linalg.md) |

GPU 上的实数分量可用 FP32，具备 FP64 能力时还可使用 FP64。Metal 不接受 FP64 或 complex128，需在调用前明确选择 FP32 或 complex64。设备选择仅应用于已接入该入口的运算。CPU 和 GPU 保留各自的存储类型，默认不会依据输入大小自动迁移。

[设备代码生成器](../src/gpu/codegen)把逐元素程序、归约、矩阵乘积和传输分别编译。设备方言定义类型、位转换和数学原语。对有行填充的二维视图，乘积内核直接使用行距。其他视图按实际步长寻址，支持负步长和广播。[寻址代码](../src/gpu/codegen/kernel.hpp)只在相邻轴步长无法合并时计算商。对于线性下标能用 32 位表示的布局，主机预先计算倒数，设备用乘积高位和一次余数比较求出精确商。较大的布局使用 64 位除法。主机复核时可复用广播的行列。内积两端都沿内维重复同一元素时，按次数精确合并乘积。

### 精度边界

- 设备代码关闭隐式乘加收缩。乘后加保留独立的乘法舍入。设备对基础指令和特殊值的处理会影响末位，尤其是会把次正规数冲为零的设备。未给出全域正确舍入保证。
- [逐元素代码生成器](../src/gpu/codegen/functions.hpp)按计算图分别收集实数和复数运算，只生成相关的辅助函数。乘除与开方在舍入有疑问时比较整数乘积。实数 `hypot` 和复数模长共用[模长内核](../src/gpu/codegen/numeric/magnitude.hpp)，`atan2` 和相角共用[象限缩减](../src/gpu/codegen/numeric/log.hpp)。共用内核可以避免同一输入在两个接口上得到不同的末位。
- [实数初等函数](../src/gpu/codegen/real)用 FMA 保留主值和舍入余项。靠近相邻浮点数中点时，[复核路径](../src/gpu/codegen/numeric/refinement.hpp)再保留一段有效位。`sinpi` 和 `cospi` 在乘 π 前先消去整周期，保留整数和半整数的精确结果。`cbrt` 先归一化，对靠近中点的候选值再检查整数立方的低位。平方根使用设备指令。
- 双精度指数、对数、三角函数和反正切复用 [CPU 系数表](../src/core/backend/tables)。生成代码时用整数位模式写入高低两部分。反正切在首个分区边界 `1/256` 附近连同减法余项一起保留商的余量。HIP 和 AMD OpenCL 的条件复算函数强制内联，避免在 gfx1103 上观察到的同一批输入多次执行结果不一致。
- 复数[指数与三角函数](../src/gpu/codegen/complex/rotation.hpp)分开保存幅度和二进制指数，乘上方向分量后才调整尺度。`expm1` 在虚部接近整圈时用 `−2 sin²(r/2)` 计算 `cos(r)−1`。`tan` 和 `tanh` 在微小分量必然下溢时保留零的符号，跳过可能溢出的指数复算。[复数幂](../src/gpu/codegen/complex/power.hpp)在相位严重抵消、指数很大等情况下，用设备上的[定点运算](../src/gpu/codegen/complex/fixed.hpp)重新确定象限。支持单精度的路径不要求设备提供双精度指令。复现方法见[实数与复数逐分量检查](validation.md#实数与复数逐分量检查)。
- 实数 `sum` 和 `mean` 在设备上分组累加高位、低位和绝对误差界，由主机合并。支持 FP64 时使用双精度部分和，其余使用单精度部分和。均值在除以项数后判定舍入，避免先把和舍入到目标精度。不确定的输出取回相关输入复核。空集合的和为零，均值为 NaN。
- 实数 `norm` 缩放输入以避免平方溢出，补偿平方和及开根残差。[设备回归测试](../tests/python/test_backend_precision.py)检查次正规数、微小项累积和顺序变化，样本允许与 CPU 相差 1 ULP。
- 向量点积由最多 1,024 个工作组分段计算，每组 128 个线程。乘积、补偿项、舍入误差和下溢标志先在组内树形合并，再由主机合并各组。只有无法判定舍入或出现异常时才取回输入。C++ 的 `gpu::dot(a, b, dst)` 接收两个同设备、同精度的一维数组，结果写入主机端一个标量的字节区间。
- 矩阵乘法按深度 16 分块，实数每组计算 16×32 个结果，复数每组计算 8×16 个结果。矩阵向量乘法使用组内并行点积。单次二维矩阵乘法的输出单元数上限为 2³²−1。
- 在支持 FP64 的设备上，常规实数矩阵乘法先判定舍入。FP32 乘积用 FP64 累加并累计绝对值。FP64 使用 TwoSum 和显式 FMA 取得加法与乘法残差，估计累加残差时的误差。通过与相邻浮点数的实际间距比较，内核把不确定的输出索引写入队列。主机读取计数后，仅对这些单元启动设备端补偿重算。复数、较短内积和仅支持 FP32 的设备直接进入补偿路径。
- 仍无法排除跨越舍入中点、非有限值或乘积下溢时，主机用[公共补偿算法](../src/core/numeric/accumulator.hpp)重算，必要时使用精确整数运算。稀疏回退只取回涉及的行列，密集回退按逻辑布局读取两个输入视图。两种路径都只写回受影响的单元，无需下载原始结果矩阵。设备计算没有调用厂商 BLAS，也未启用 TF32。

## 构建与发现

| CMake 开关 | 运行条件 |
| --- | --- |
| `RADIX_ENABLE_NEON` | AArch64 目标，默认可使用 Advanced SIMD |
| `RADIX_ENABLE_SVE` | Linux AArch64，编译器支持 SVE，操作系统报告 HWCAP_SVE。仅 SVE 源文件使用 `-march=armv8-a+sve` |
| `RADIX_ENABLE_OPENCL` | 构建时找到 `CL/cl.h`，可指定 `RADIX_OPENCL_INCLUDE_DIR`。运行时加载系统 OpenCL 驱动并筛选 GPU |
| `RADIX_CUDA_STATIC` | 默认 `AUTO`，探测 `nvcc` 并尝试预编译固定内核。`ON` 要求 PTX 构建成功，`OFF` 仅使用 NVRTC |
| `RADIX_ENABLE_CUDA` | 64 位 Windows 或 Linux，CUDA Driver 与 NVRTC 均可加载。Windows 按 `CUDA_PATH` 查找工具包 |
| `RADIX_ENABLE_HIP` | 64 位 Windows 或 Linux，AMD HIP 6/7 运行时和 COMGR。通过 [HIP R0600 设备属性](https://github.com/ROCm/HIP/blob/rocm-6.4.0/include/hip/hip_runtime_api.h)选择架构，使用 [COMGR](https://github.com/ROCm/llvm-project/blob/amd-staging/amd/comgr/include/amd_comgr.h.in) 编译、链接设备代码，再用 HIP Module API 启动 |
| `RADIX_ENABLE_METAL` | Apple 平台上用 Objective-C++ 编译，链接 Foundation 和 Metal，运行时编译 MSL |

这些开关默认开启，仅在适用平台构建。可用 `RADIX_ENABLE_SIMD=OFF` 关闭 CPU 向量内核，或在启动进程前设置环境变量 `RADIX_DISABLE_SIMD=1`、`RADIX_DISABLE_SVE=1` 控制分派。驱动不可用时会略过该入口，显式选择不可用设备将报错。

## 验证范围

dev19 的新函数验证见[精度记录](dev19.md)。以下为 dev18 的验证结果。

当时在 Windows 的 NVIDIA GeForce RTX 4050 Laptop GPU 和 AMD Radeon Graphics 上运行。两块卡分别测试 OpenCL，并额外测试 CUDA 与 HIP。下表统计 [MPFR 脚本](../accuracy/tensor.py) 的结果，复数实部和虚部分别计数。样本包括 FP32、FP64、跨量级与强消去输入，覆盖两个方向的归约、65,539 项实数点积、矩阵向量乘法、二维矩阵乘法、复数点积、共轭点积和复数矩阵乘法。

| 真机路径 | 核对分量 | 与 MPFR 不同的分量 |
| --- | ---: | ---: |
| NVIDIA OpenCL | 3,676 | 0 |
| AMD OpenCL | 3,676 | 0 |
| NVIDIA CUDA | 3,676 | 0 |
| AMD HIP | 3,676 | 0 |

独立的 [CPU 对照](../benchmarks/core_accuracy.py)检查了 dev17 和 dev18 的 542,086 个共同样本，未发现输出变化。设备初等函数和第三方库对照见[性能与精度报告](performance-dev18.md)。上述数字不代表吞吐量或所有输入的误差上限。

AArch64 使用 GCC 15 交叉构建，在 QEMU 上用 Cortex-A72 验证 NEON、线程调度、张量和设备接口。未进行 ARM 真机性能测量。Metal 加入了 [macOS 构建与测试任务](../.github/workflows/ci.yml)，本次 Windows 环境无法编译或运行 Metal。无 GPU 的 CI 环境只执行构建与可用性检查。
