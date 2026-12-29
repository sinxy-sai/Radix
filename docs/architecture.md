# Radix 架构与算法

## 依赖关系

C++ 和 Python 共享六个原生模块。`radix::radix` 汇总公共目标。Python 负责输入整理和表达式记录，C++ 负责类型规则、调度与计算。下图的箭头表示链接依赖。

```mermaid
graph LR
    T[tensor] --> L[linalg]
    T --> E[elementary]
    T --> A[arithmetic]
    T --> C[core]
    T --> B[gpu]
    B --> C
    L --> A
    E --> A
    L --> C
    E --> C
    A --> C
```

| 目标 | 接口与实现 | 职责 |
| --- | --- | --- |
| `radix::core` | [core.hpp](../include/radix/core.hpp) · [src/core](../src/core) | [多维数组、视图与广播](core.md)、内存、精度策略、线程调度与错误分类 |
| `radix::arithmetic` | [arithmetic.hpp](../include/radix/arithmetic.hpp) · [src/arithmetic](../src/arithmetic) | 任意精度整数、定点数、浮点四则运算、绝对值、取整、余数 |
| `radix::elementary` | [elementary.hpp](../include/radix/elementary.hpp) · [src/elementary](../src/elementary) | 自研开方、幂、指数、对数、三角和反三角内核 |
| `radix::linalg` | [linalg.hpp](../include/radix/linalg.hpp) · [src/linalg](../src/linalg) | 实数和复数乘积、向量归约、矩阵分解、线性系统、最小二乘 |
| `radix::gpu` | [gpu.hpp](../include/radix/gpu.hpp) · [src/gpu](../src/gpu) | 设备发现、驻留存储、运行时编译、队列与内核缓存 |
| `radix::tensor` | [tensor.hpp](../include/radix/tensor.hpp) · [src/tensor](../src/tensor) | 执行表达式与任意轴归约，向 CPU 或设备内核提交运算 |
| `radix::radix` | [radix.hpp](../include/radix/radix.hpp) | 聚合公共接口及链接依赖 |

五个上层模块都公开链接 Core。初等函数和线性代数私有链接基础算术，以便在区间细化和病态矩阵复核中使用 `BigInt`。[CPU 分派](../src/core/backend)和处理器检测编入 `radix::core`。设备运行时位于 `src/gpu`，单独链接 `radix::gpu` 即可使用。基础算术与初等函数使用内部的[逐元素遍历](../src/core/backend/elementwise.hpp)和[复数遍历](../src/core/backend/complex.hpp)。

实数和复数数组入口接受 `VectorView<T>`，结果由 `Buffer<T>` 持有，也提供写入现有存储的 `_into` 接口。比较操作写入单字节 `Mask`。二元视图可以等长，也可以有一侧长度为 1，此时另一侧决定结果长度，包括空数组。长度不兼容时抛出 `ShapeError`。

Core 提供[表达式模板](../include/radix/core/expression.hpp)、[指令与寄存器校验](../src/core/array/program.cpp)和[按轴遍历计划](../src/core/array/reduction.cpp)。独立链接 Core 可用内联表达式和 `fold_into`。链接 Tensor 后，[C++ 的 `tensor::execute`](../include/radix/tensor/execute.hpp) 与 [Python 表达式](../python/radix/_expression.py) 都把运算转换为 `tensor::TypedProgram`。两者在类型提升前先完成较低精度子树的舍入。[CPU 执行器](../src/tensor/typed.cpp)按块执行，[逐元素内核](../src/tensor/host/elementwise.cpp)每次处理至多 2048 个元素。

[CPU 绑定](../src/tensor/host/plan.cpp)保存物理布局和分块遍历计划。[编译分块](../src/tensor/host/compile.cpp)时，先匹配能共用中间结果的相邻指令，再为寄存器分配位置。只有最后一次读取结束，下一条指令才能复用该位置。`a*b` 只在紧随其后的加法左侧用一次且无需导出时，可以和加法共用两次舍入的 `multiply_add`。`sin` 和 `cos` 等成对运算按原寄存器顺序写回两个结果。单条连续实数指令直接调用数组内核。

每个工作线程在一次执行中为每种需要暂存的数据类型分配至多一块[缓冲区](../src/tensor/host/registers.hpp)。连续且对齐的浮点和复数输入可直接读取，广播和带步长的输入按块收集。计划只共享分配位置和指令，缓冲区地址由每次调用单独绑定。GPU 从同一份原始指令生成设备代码。Python 表达式和执行计划通过 [tensor.py](../python/radix/tensor.py) 提供，Core 负责类型、布局、内存和执行配置。

[原生计划](../src/core/array/plan.cpp)调度就绪节点并保留寄存器编号。绑定时按零步长轴折叠可重复的输入和跨块中间值。Python 中类型匹配的主机数组可直接调用归约和乘积内核。表达式、驻留设备、类型转换等情况复用与 `gpu.plan` 相同的建图及绑定路径。CPU 使用[带步长的乘积内核](../src/linalg/views.cpp)，GPU 根据消费者决定主机结果是否还要写回设备。计划计量范围见 [dev23](dev23.md)。

[设备层](../src/gpu/device.cpp)负责设备发现、存储和参数提交。[设备能力](../src/gpu/capability.cpp)根据设备、类型和运算选择可用路径。[视图](../src/gpu/view.cpp)校验布局、重叠与复制，[计划绑定](../src/gpu/binding.cpp)安排临时缓冲和主机输出。[执行器](../src/gpu/execute.cpp)借用输入与输出视图，执行预编译或动态生成的内核。[归约和矩阵乘积](../src/gpu/collectives.cpp)将带误差界的部分和或存疑的输出交给[主机复核](../src/gpu/review.cpp)。[驱动接口](../src/gpu/driver.hpp)隔离 OpenCL、CUDA、HIP、Metal 的上下文、缓冲区和命令提交。

[运算表](../include/radix/core/program.hpp)统一指令标识、输入数量、数域、存储规则、CPU 分派组和公开模块。[设备函数名](../src/gpu/codegen/symbols.hpp)由 GPU 模块内部维护，[能力查询](../src/gpu/capability.cpp)与[程序生成](../src/gpu/codegen/program.cpp)共用这份映射。C++ 的 [`tensor::apply`](../include/radix/tensor/apply.hpp) 和 [Python 表达式](../python/radix/_expression.py)共用 `resolve`。`TypedProgram` 给每个寄存器记录存储类型，指令保留计算精度，多个结果可以引用同一子图。[计划器](../src/core/array/plan.cpp)计算寄存器的最后使用位置并生成执行块。[CPU 执行器](../src/tensor/typed.cpp)依据[寄存器生存期](../src/tensor/host/registers.hpp)复用同类型的临时空间。[逐元素块](../src/tensor/host/elementwise.cpp)借用连续实数与复数输入，直接写入块的结果数组，只对带步长或需要规范化的输入分片收集。GPU 根据精度转换、参数和指令预算切分程序，跨块保留必要的中间结果。[可复用的原生计划](dev22.md)为每个寄存器保留逻辑形状，为逐元素输入记录广播映射。归约和乘积各自形成执行块，允许共享输入和不同形状的输出。GPU 在绑定时确定物理步长、输出暂存和复核工作区，运行时把动态视图参数单独传给内核。

[线性代数](linalg.md)、Tensor 与设备层共用[补偿累加器](../src/core/numeric/accumulator.hpp)、[移位乘加误差界](../src/core/numeric/shift_bound.hpp)及[误差自由变换](../src/core/numeric/compensated.hpp)。当误差区间触及舍入中点，[精确累加器](../src/core/numeric/exact.cpp)用正负两组固定长度的整数保留全部有效位。相同项可以按次数合并。均值直接舍入精确和与计数的商，二范数将平方和与候选舍入中点的平方比较。接口与存储都在 Core 内部，设备复核无需链接任意精度整数库。

线性代数将 CPU 矩阵乘法的容量、分块与并行预算集中在[打包和调度计划](../src/linalg/gemm/plan.hpp)。[复数矩阵乘积](../src/linalg/complex.cpp)把一列展开为两列实数复用乘积内核。[矩阵输入检查](../src/linalg/matrix_ops.hpp)集中处理有限值、行步长和对称性，Cholesky 与对称特征值分解复用同一套检查。[LU 分解](../src/linalg/factorization/lu.cpp)和 [Cholesky](../src/linalg/factorization/cholesky.cpp)在主元过小时可使用[精确分解](../src/linalg/factorization/exact_factor.cpp)。[三角求解](../src/linalg/factorization/substitution.cpp)按列重算缩放丢失精度或中间值溢出的右端项。[迭代改进](../src/linalg/factorization/refinement.cpp)记录每列残差的计算误差，逐分量检查舍入余量。[求逆](../src/linalg/factorization/inverse.cpp)根据矩阵尺度和结构选择带偏移残差或逐分量误差界。[正交变换](../src/linalg/orthogonal)集中实现 QR、对称特征分解、SVD 和最小二乘，复用分块的 Householder 反射及 Givens 旋转。

[向量归约](../src/linalg/kernels/reduce256.cpp)与[流式矩阵乘法](../src/linalg/gemm/stream256.cpp)共用[AVX2 累加器](../src/linalg/kernels/lanes256.hpp)。[AVX-512 归约](../src/linalg/kernels/reduce512.cpp)在恢复低位的同时验证每次更新后的主和。[矩阵乘法](../src/linalg/gemm/gemm.cpp)按临时空间预算划分输出区域。[打包](../src/linalg/gemm/packing.hpp)从[逻辑矩阵视图](../src/linalg/gemm/operand.hpp)装载数据，按步长选择[连续读取、寄存器转置或逐项读取](../src/linalg/gemm/pack_copy.hpp)，收集各块的范围和有效位数，全部就绪后统一选择[计算方式](../src/linalg/gemm/policy.hpp)。[输出块](../src/linalg/gemm/tile.hpp)负责分段累加、舍入判断及按元素重算。[面板检查](../src/linalg/gemm/panel.hpp)确定能否直接读取左矩阵，是否需要[行列修正](../src/linalg/gemm/pairs.hpp)。[误差界](../src/linalg/gemm/guard.hpp)根据内维和有效位数决定分块方式。[寄存器微内核](../src/linalg/gemm/registers.hpp)在段内或合并时恢复舍入残差。若整个内积可精确累加且整数系数足够小，可将已打包的面板[原地转换](../src/linalg/gemm/fixed.hpp)，用独立编译的[整数点积内核](../src/linalg/gemm/fixed512.cpp)分别累加高、低位。

[矩阵向量乘法和二范数](../src/linalg/kernels/inner.hpp)直接读取连续向量或带行步长的矩阵。它们与浮点矩阵内核共用[向量操作](../src/core/backend/simd/fp64.hpp)，分别编译为 AVX2 和 AVX-512 两个版本。大矩阵分块和向量的固定分段由[线程调度器](../src/core/execution/thread_pool.cpp)分配，工作线程只写入自己的分段或输出块。应用依赖的系统线程库通过 `Threads::Threads` 导出。Radix 不链接 OpenBLAS 或 oneMKL。

批量计算在 C++ 中遍历连续区间或有符号步长视图。后端独立于 Python。新增算法先规定标量的定义域和精度，再实现两种精度的批量入口、绑定、独立参考检查和基准用例。

### 内核归属

- [CPU 后端](../src/core/backend)包含[分派接口](../include/radix/core/backend.hpp)、[内核注册表](../src/core/backend/registry.cpp)、[补偿运算适配](../src/core/backend/compensated.hpp)和[逐元素遍历](../src/core/backend/elementwise.hpp)。[Core 遍历器](../src/core/array/iterator.cpp)合并多维布局中的相邻轴。绑定可以把一维数组的指针和步长直接交给[同一套逐行内核](../src/core/array/map.cpp)。当输出步长为 −1 时，内核同时翻转所有输入的遍历方向，常量只求值一次，连续段直接访问，[简单算术](../src/core/backend/strided.hpp)可以直接对带步长的元素运算，其余按缓存预算分块读写。后端模板负责长度检查、广播和调用向量前缀，余下元素交给[标量循环](../src/core/backend/scalar/elementwise.hpp)。允许原地写入时，可能回读输入的内核先完成一块内的舍入复核，再将结果写回。
- [共享 SIMD 层](../src/core/backend/simd)提供[硬件检测](../src/core/backend/simd/features.cpp)和[双精度向量操作](../src/core/backend/simd/fp64.hpp)。各模块的 `kernels/` 保留专用算法和入口，按指令集单独编译。这样仅使用算术库的程序无需链接矩阵或初等函数内核。
- [公开头文件](../include/radix)按模块归类。初等函数内联入口所需的[分派声明](../include/radix/elementary/detail/dispatch.hpp)随模块安装。应用直接包含 `<radix/elementary.hpp>` 即可。仅库内部和绑定使用的[输出存储访问](../src/core/memory/buffer_access.hpp)位于 `src/core/memory/`。
- [基础算术内核](../src/arithmetic/kernels/basic.hpp)让 AVX2 和 AVX‑512 共用舍入、NaN、正负零和相邻浮点数规则。向量装载、掩码和位运算由共享 SIMD 层提供。三输入运算先区分 7 种非空数组与单元素组合，分别保留 `fma` 的一次舍入和 `multiply_add` 的两次舍入。
- [标量内核](../src/elementary/scalar)、[复数函数](../src/elementary/complex)、[向量内核](../src/elementary/kernels)与[舍入复核](../src/elementary/refinement)分开存放。[查找表和多项式系数](../src/elementary/tables)由 [MPFR 脚本](../accuracy/generate_tables.py)统一生成，测试按文件核对。[模块分派](../src/elementary/dispatch.cpp)根据运算表和 CPU 能力选择标量、短数组和向量实现。
- [顶层 CMake](../CMakeLists.txt)负责模块依赖顺序、绑定、测试与安装。各模块的 `CMakeLists.txt` 声明自己的翻译单元和链接依赖。例如，[线性代数](../src/linalg/CMakeLists.txt)将矩阵乘积、[直接分解与求解](../src/linalg/factorization)和[正交算法](../src/linalg/orthogonal)分别编译到 `radix::linalg`。
- [构建规则](../cmake/Simd.cmake)只在指定源文件上启用 AVX2、FMA3、AVX-512 或 VNNI。模块先检查运行时特性，再进入对应的翻译单元。构建禁用 SIMD 时不引入任何向量实现。

### 复数运算的边界处理

复数加减在等长输入上复用实数内核，广播时由[交错向量内核](../src/arithmetic/kernels/complex_binary.hpp)复制标量。CPU 乘除使用[同一组误差界](../src/core/numeric/complex.hpp)。两个 `float` 的乘积可以用 `double` 精确表示。对 `double` 输入，FMA 恢复乘积的低位，TwoSum 保留加减的余量。AVX2 和 AVX‑512 的[批量运算](../src/arithmetic/kernels/complex_precision.hpp)先检查各分量能否确定舍入方向。当多个分量抵消时，在向量内重新归一化余量，对仍有疑问的元素再做整数复核。纯实或纯虚的右操作数可分别计算两个分量，同时保留零乘积的符号。写回前完成复核，允许任一输入与输出完全重叠。

复数乘法的每个分量只有两个带符号乘积。单精度输入的乘积能用双精度精确表示。和落在单精度舍入中点时，用和分别减去两项，检查能否还原另一项。两次都成功时，其中一次一定满足 FastTwoSum 的大小顺序，因而可以确认加法没有丢位。

双精度向量的误差区间跨过舍入边界时，若两个乘积的绝对值都不小于 `2⁻⁹⁰⁰`，FMA 可精确给出乘积余量。再用两次 TwoSum 合并两个乘积余量和加法余量。最后两个低位恰好互相抵消时，只需把合并后的高位加回原和并舍入一次。其余仍无法确定的分量交给整数运算。

[整数复核](../src/core/numeric/products.cpp)将它们对齐到 126 位。每个双精度乘积最多占 106 位，发生严重抵消时两个乘积都能完整保留。两项量级相差太大时，将窗口下方仍有非零位的较小项舍入到奇数，保留它落在中点哪一侧的信息。[除法](../src/core/numeric/integer_rounding.hpp)从未舍入的分子和分母取最高 64 位估商，余数接近中点时再比较完整整数。精确抵消得到正零，非零分子发生下溢时保留它的符号。设备使用独立的[代码生成器](../src/gpu/codegen/complex/arithmetic.hpp)。

[平方根](../src/elementary/complex/root.cpp)、[对数](../src/elementary/complex/log.cpp)、[反函数](../src/elementary/complex/inverse.cpp)和[幂](../src/elementary/complex/power.cpp)分别处理各自的分支切线。对复数幂，实轴、虚轴和对角线上的整圈相位可以先约去。一般输入的指数很大或相位出现严重抵消时，[定点区间](../src/elementary/refinement/complex_power.hpp)按指数大小加精，先确定象限，再分别判断两个分量的上溢或下溢。

复数对数和反函数共用[角度与对数内核](../src/elementary/kernels/complex_polar.hpp)。单精度标量先用双精度按象限查反正切表，向量保留八分圆归约。正增量小于 `1/256` 时，直接计算 `log1p(t)` 的六次展开，截断误差至多为 `t⁷/7`，避免 `1+t` 舍掉小量。双精度 FMA 路径把角度多项式的低位保留到换底之后。对平方模和 `1+t`，先把输入低位除以高位作为对数修正，再检查区间两端的舍入结果。

计算 `atan(x+iy)` 时可先取 `x,y` 的绝对值。设 `d = x² + (y−1)²`，虚部用 `log1p(4y/d)/4`，实部用 `atan2(2x, −d−2(y−1))/2`，最后恢复符号。[参数归约](../src/elementary/kernels/complex_inverse.hpp)复用高低位表示的 `d`。即使 `d+2(y−1)` 接近零，`d` 和 `|y−1|` 都不超过角度向量的长度 `√d · hypot(x,y+1)`。这样可以按向量长度控制绝对误差。查表切换点与单位圆附近的输入用 [MPC 复核](../accuracy/test_extended.py)。

CPU 上的单、双精度复数指数、正余弦、双曲正余弦共享[分量计算](../src/elementary/kernels/complex_rotation.hpp)。先把相位和尺度各自保留为高低两项，在乘积算完后再舍入。[AVX2 与 FMA 内核](../src/elementary/kernels/complex_rotation256.cpp)按分量检查舍入边界。区间两端结果不一致、相位过大或尺度接近溢出时，由[标量路径](../src/elementary/complex/rotation.cpp)重新计算该元素。原地执行 `sincos` 时，先保存仍要复核的输入，允许任意一份输出覆盖输入。

对 `expm1(x + iy)`，当 `x` 接近 `-log(cos(y))` 时，实部可能比两个相减的数小很多。小参数用 `expm1(x) + (cos(y) - 1) * exp(x)` 计算，复核时使用 `-sin(y)² / (1 + cos(y))` 表示余弦差。严重相消时先用[多字浮点区间](../src/elementary/refinement/wide.cpp)，仍无法决定舍入则[增加定点位数](../src/elementary/refinement/adaptive.cpp)。`complex64` 的双精度中间结果也会遇到这种相消，因此共用同一条复核路径。

对 `exp2(x + iy)`，先把 `y ln(2)` 舍入到一个浮点数可能改变象限。[CPU 缩放与旋转](../src/elementary/complex/scaling.cpp)和[设备代码生成器](../src/gpu/codegen/numeric/phase.hpp)用同一份 1,280 位的 [2 ln(2) / π 表](../src/core/numeric/quadrants.hpp)求大相位的象限和余角。常规范围用乘积余量修正正余弦。指数接近上溢时，先计算两个分量的有效数字，再分别恢复指数，以保留仍然有限的分量。

### CUDA 内核如何编译

[构建规则](../cmake/Devices.cmake)保持 CUDA Driver 动态加载。静态和动态两条路径都关闭隐式乘加收缩与次正规数清零，并启用精确除法和开方。

1. 构建时可由 `nvcc --ptx` 编译 [static.cu](../src/gpu/cuda/static.cu)。[嵌入脚本](../cmake/CudaPTX.cmake)将结果写入构建目录下的头文件。连续实数四则、乘后加、显式 FMA 和实数点积可以使用该模块，长度通过内核实参传入。
2. [通用算法](../src/gpu/codegen/)配合 [CUDA](../src/gpu/cuda/codegen.cpp)、[HIP](../src/gpu/hip/codegen.cpp)、[OpenCL](../src/gpu/opencl/codegen.cpp) 和 [Metal](../src/gpu/metal/codegen.cpp) 的语言适配器生成动态内核。融合图、任意布局、复数和分块乘法等使用此路径。[CUDA 驱动](../src/gpu/cuda/driver.cpp)选择 NVRTC 和设备共同支持的计算能力，使用虚拟文件名 `radix.cu` 编译为 PTX。
3. CUDA 驱动加载 PTX 后查找内核并提交。静态模块按设备单独持有，每个入口只在首次调用时查找一次。[动态启动层](../src/gpu/native.hpp)在栈上准备驱动参数。已经提交的内核出错会报告失败，避免重复写回。

四个驱动共用[内核缓存](../src/gpu/kernel_cache.hpp)。设备队列的互斥锁保护查找、编译和提交。每台设备按最近访问时间保留至多 64 份运行时编译结果。执行计划保存不可变源码的共享引用和上次命中的位置，每次提交都核对该位置是否仍然对应同一份源码。若位置失效或换了计划，就按源码全文查找，命中后共享字符串。编译失败时保留原缓存。CUDA 和 HIP 在卸载被替换的模块前先同步设备，计划从不保存已经卸载的函数地址。见[替换与失效测试](../tests/cpp/test_kernel_cache.cpp)。

运行 CUDA 后端需要 NVIDIA 驱动和 NVRTC。无 `nvcc` 时默认只构建动态路径。Metal 运行时还会编译着色器，因此 Apple CI 要求发现设备、实际执行内核并运行独立精度检查。

### 运行时分派与硬件加速

[运行时分派](../src/core/backend/simd/features.cpp) 在第一次使用时检测 CPU 和操作系统对 AVX2 寄存器的支持。在此基础上独立检测 FMA3。基础算术、初等函数和线性代数还会检查 CPU 和操作系统能否使用 AVX-512，包括掩码和 ZMM 寄存器状态。整数点积额外检测 AVX-512 VNNI，构建时也会检查编译器是否支持该指令。`core.backend` 报告可用的最高逐元素后端。具体运算可用 `core.kernel_for(name, dtype, size, broadcast=False)` 或 C++ 的 `backend::select(op, bits, size, broadcast)` 查询。结果描述独立、连续输出的主路径，尾部和异常元素仍可能转入标量函数。

[注册表](../src/core/backend/registry.cpp)在首次查询时根据处理器型号、指令集与环境开关，分别生成两种精度的分派表。之后每批输入只需要查看该运算的最短向量长度、短数组范围、宽向量阈值和广播状态。当前调优配置只匹配 AMD 19h 家族 74h 型号，其他 CPU 保留通用配置。`core.cpu_profile` 返回选中的配置。查询和执行使用同一张表。

基础浮点运算和初等函数的 C++ `*_into` 与拥有输出的入口共享遍历代码。独立输出允许向量内核先写近似值，再读取原输入修正异常项。精确原地别名使用安全的标量遍历，部分重叠及与广播输入重叠会在写入前拒绝。`multiply_add` 没有重算步骤，支持精确原地向量写入。Python 的 `out=` 只借用满足形状、类型、布局、对齐和可写要求的数组。

[标量入口](../include/radix/elementary.hpp) 除开方外都内联读取[函数表指针](../include/radix/elementary/detail/dispatch.hpp)。启用 FMA 构建时，指针初始指向[首次调用入口](../src/elementary/dispatch.cpp)，检测后指向普通表或[硬件加速表](../src/elementary/scalar/native.cpp)。多线程同时首次进入时会选中同一张表。两张表都以常量初始化，指针只切换目标，不发布动态数据，因此可以使用宽松原子读写。

从 dev13 开始，选中 `native` 表后，一元初等函数在 C++ 标量入口直接调用对应实现。首次检测和运行时禁用 FMA 的调用保留间接路径。编译时关闭 FMA 的构建将 `native` 直接绑定到通用实现。双精度 `pow` 和 `atan2` 继续通过函数表调用。

FMA 标量和四路 AVX2 的 `exp` 共享 [1,024 格表与还原公式](../src/elementary/kernels/scaled_exp.hpp)。向量先把越界或非有限输入替换成零再查表，保留原始掩码，最后只对越界元素和舍入不确定的元素调用标量入口。`exp2`、`expm1` 和 `pow` 继续使用各自的归约和修正步骤。

从 dev12 开始，[FMA 对数表和指数表](../src/elementary/kernels/fused_power.hpp)在编译时把同格的两个数排在一起。[AVX2 内核](../src/elementary/kernels/avx2/power.hpp)每次读取完整的 16 字节表项，再把四个表项的高低位分别排回输入顺序。连续双精度 `log`、`log2`、`log10` 直接从各个输入的尾数高十位计算偏移。单精度的 `log2` 和 `log10` 先转换为双精度，使用转换后的尾数查表。

在双精度对数以及单精度 `log2`、`log10` 的 FMA 路径上，若四个输入都满足 `|x−1| ≤ 2⁻⁸` 时，直接对精确差 `x−1` 展开并按目标底数判定舍入。其他分组的每个查表索引都受尾数掩码限制，符号位和指数位无法使索引越界。只将非正数、双精度次正规数、非有限数以及舍入无法确定的位置交给标量函数。

长度 1 到 3 的双精度 `acos` 在确认支持 AVX2 和 FMA3 后走[专用入口](../src/elementary/trigonometry.cpp)。[求值代码](../src/elementary/scalar/native.cpp)按实际长度读取一项或两项，长度 3 依次处理两项和一项。两项共用向量指令，每项独立选格、计算和判断舍入。靠近 ±1 时，开方修正与小区间上的反正弦级数并行计算。区间端点无法确定舍入时，复用标量算法。首次调用尚未完成 CPU 检测时使用原有分派。

[单精度 `log` 入口](../src/elementary/exponential.cpp)对长度 1 直接计算标量值。长度至少为 2 时，首次调用可以选择与标量相同的函数表，之后只需检查表指针。启用 AVX2 和 FMA3 时，长度 2 到 8 的分组数和尾部大小在编译时确定。两项通常用两路双精度计算，三项用最后一个输入填充第四路，均只读写视图内的元素。长度 9 及以上每次处理四项，尾部按剩余的一、二或三项单独计算，不与上一组重叠。长度不超过 32 时以一个掩码记录整段需要重算的位置，更长的数组按组修正。

单精度 `log` 与双精度实现共用对数表。两项、长度 3 到 5 的首组、长度 9 到 32 的各完整分组以及更长数组开头的连续完整分组可在所有输入都接近 1 时直接计算 `x−1`。其他分组从 binary32 提取格号和指数。两种算法都用 binary64 求五次多项式，两个端点舍入到不同的 binary32 值时按位置重算。含特殊值的向量分组通过整数位判断区分正负零、负数、无穷和 NaN，直接填入结果。正次正规数先精确归一化再查表。单元素尾部只对正有限数使用表。

[初等函数分派](../src/elementary/dispatch.cpp)在支持 AVX2 和 FMA3 时为长度 4 到 32 的双精度 `log`、两种精度的 `acos` 和 `atan` 选择[短数组实现](../src/elementary/kernels/avx2/fma.cpp)。每组将四个结果直接写入目标缓冲区。最后一组允许与前一组重叠，读取始终在视图内。各组的四位重算掩码按起始下标移位并合并，最后统一修正，重叠位置最多重算一次。

四路 `asin` 和 `acos` 在 |x| > 1/2 时直接把 (1 − |x|)/2 作为半角参数的平方。FMA 版 `acos` 先将端点、越界值和 NaN 所在的位置临时置零，使同组其他输入可继续计算，再单独处理这些位置。长度 4 到 32 的单精度 `acos` 用双精度计算区间端点，转换为单精度的结果不一致时按位置重算。其余分支保留开方与乘减的残差修正。`atan` 按 1 + |x| 的指数和七位小数查表，缩小余量后使用九次多项式，逐元素判定舍入。详见[误差估算](fused-rounding.md)和[实测结果](history/comparison-log-repair.md)。

数组入口按批选择 [AVX2 + FMA 内核](../src/elementary/kernels/avx2/fma.cpp) 或普通 AVX2 内核。[融合乘加](../src/elementary/kernels/fma_ops.hpp) 用一条指令计算乘积的舍入残差 `a*b − p` 或求商、开方时的 `x − a*b`。普通实现用 Dekker 拆分求残差。多项式和部分补偿步骤显式选择融合乘加，编译器不自动合并其他乘加表达式。两种配置的中间舍入可能不同，最后一位允许在精度阈值内变化。三角函数有独立的标量快速路径和舍入检查，测试逐项核对两种入口的结果。

| 功能 | 构建时排除 | 启动前关闭 | Python 检查 |
| --- | --- | --- | --- |
| AVX2 及 FMA3 | `-DRADIX_ENABLE_SIMD=OFF` | `RADIX_DISABLE_SIMD=1` | `radix.core.backend` |
| FMA3 及依赖它的内核 | `-DRADIX_ENABLE_FMA=OFF` | `RADIX_DISABLE_FMA=1` | `radix.core.fma_enabled` |
| AVX-512 及 VNNI | `-DRADIX_ENABLE_AVX512=OFF` | `RADIX_DISABLE_AVX512=1` | `radix.linalg.gemm_backend()` |

各项能力在首次使用时缓存，部分检测在导入 Python 模块时完成。改变环境变量后需启动新进程。FMA3 用于下表的指数、对数、幂、三角和反三角函数，单精度输入也在双精度中间值上执行补偿。

| 批量运算 | 实现 |
| --- | --- |
| `add`、`subtract`、`multiply`、`divide` | [AVX2](../src/arithmetic/kernels/avx2.cpp) 每组 8 个单精度或 4 个双精度元素，支持单元素广播。输出至少 256 字节时可用 [AVX-512](../src/arithmetic/kernels/avx512.cpp)，每组宽度翻倍。输入输出步长同为 2 时，四则运算和开方可以使用[交错掩码读写](../src/core/backend/simd/interleaved512.cpp)，保留中间元素 |
| `multiply_add`、`fma`、`clip` | [三输入遍历](../src/arithmetic/kernels/ternary.hpp)为 AVX2 和 AVX-512 共用七种广播组合。`multiply_add` 先乘后加，保留两次舍入。`fma` 只舍入一次 |
| `abs`、`trunc`、`floor`、`ceil`、`round`、`rint` | 位掩码、向量舍入和中点修正 |
| `floor_divide`、`remainder`、`divmod` | 显式 FMA 保留乘积低位，按除法残差纠正跨过整数的商 |
| 比较、分类与 `where` | AVX2 或 AVX-512 压缩掩码为单字节，直接选择对应分支的元素 |
| `sqrt` | 连续数组使用硬件向量开方。x86-64 和支持 Advanced SIMD 的 AArch64 对单个数和数组尾部也使用硬件开方，其他平台使用逐位算法 |
| `exp`、`exp2`、`expm1` | AVX2 每组 4 个双精度中间值，单精度输入在 AVX-512 上每组扩展到 8 个双精度值。指数还原前保护越界输入 |
| `log`、`log2`、`log10`、`log1p` | 按位拆分指数、并行查表与多项式求值。`log1p` 同步补偿加法残差 |
| `pow` | 两个输入都可广播。正底数的常用固定指数可直接计算，其他常规输入使用对数与指数分段表 |
| `sin`、`cos`、`tan` | 双精度按象限选择级数，正切保留商的低位。单精度按 π 归约，正切使用连分式 |
| `asin`、`acos`、`atan`、`atan2` | 通过半角或加角公式缩小参数，半角计算保留硬件开方的残差 |
| `cbrt`、`hypot` | 立方根按指数分段拟合，双精度再做补偿 Newton 迭代。斜边用双精度精确平方或带残差的平方和，边界处比较[中点的平方](rounding-bounds.md#cpu-斜边和二范数) |
| `frexp`、`ldexp`、`scalbn`、`modf` | 按位处理指数和符号，次正规数和溢出通道按需单独处理 |
| `sinpi`、`cospi`、`sincos` | 直接归约半圈或共享角度归约与两组级数 |
| 双曲函数与反函数 | 分段表和局部级数，按幅度切换到带补偿的指数、对数或平方根 |

从借用视图读取时允许首地址未按向量宽度对齐。通用向量前缀处理完整组，通常由标量循环接管尾部。单精度对数等专用入口可以自行处理尾部。[余数内核](../src/arithmetic/kernels/remainder.hpp)由 AVX2 + FMA3 和 AVX-512 共用。它同时支持两侧的单元素广播。`fmod` 检查向零截断后的余数，`ieee_remainder` 遇到半整数商时按偶数规则复核，`floor_divide`、`remainder` 和 `divmod` 共享带符号的修正。即使商、余数交叉写回两个输入，复核也使用寄存器中保存的原值。大整数与定点数独立于浮点数组后端。

单精度标量按函数族分为[指数、对数和幂](../src/elementary/scalar/single/power.cpp)与[三角和反三角](../src/elementary/scalar/single/angles.cpp)。两者共用[舍入判定](../src/elementary/scalar/single/common.hpp)。常规参数下，内核在双精度中包围真值，检查两个端点能否舍入到同一个单精度值。对正规范围的 `exp`、`exp2` 和 `pow`，直接检查结果到最近舍入中点的距离。输入越界或结果不确定时调用双精度实现，若结果恰好处于单精度中点，再[从原参数重新判断方向](rounding-bounds.md#单精度的二次舍入)。

[单精度向量入口](../src/elementary/kernels/single/batch.hpp)将每组 4 个 AVX2 或 8 个 AVX-512 输入扩展到双精度。指数和对数家族、幂、圆函数、半圈角与反三角函数按各自的误差预算检查单精度舍入端点，保留需要标量复核的位置。`sincos` 共用角度归约，按两项的联合掩码复核。[AVX-512 入口](../src/elementary/kernels/single/avx512.cpp)还处理 `sinh`、`cosh` 和 `tanh`。实际长度门槛由[分派表](../src/core/backend/registry.cpp)和 CPU 型号决定，短数组专用内核优先。

[单精度对数和幂](../src/elementary/kernels/single/power.hpp)在 AVX2 上用对称变量展开对数。AVX-512 使用 16 个中心，在寄存器内按高位选择常数。`log1p` 在零附近保留输入的全部有效位。`pow` 合并对数、乘积和指数的误差预算。[正切](../src/elementary/kernels/single/circle.hpp)与双曲正切复用连分式，使用相反的平方项符号。极点附近或归约参数超出范围时按元素返回标量路径。

[双精度初等函数的 AVX2 实现](../src/elementary/kernels/avx2/power.hpp) 与标量共享对数、指数和幂的多项式。正弦、余弦、正切的数组路径按象限归约，标量路径在常见范围内用更细的角度表。若一个分组里出现需要额外处理的值，例如需定点归约的角度、负数底数或接近溢出的幂，相应的元素或分组调用标量内核，后续组仍可向量化。Windows x64 的栈仅保证 16 字节对齐。MinGW GCC 构建会检测汇编器是否能为 AVX2 翻译单元生成非对齐读写，避免 32 字节临时值在栈上触发对齐错误。

### 大整数与定点数

[BigInt](../include/radix/arithmetic/big_int.hpp) 用独立符号位和低位在前的 32 位字数组表示整数。零没有有效字。[十进制转换](../src/arithmetic/integer/conversion.cpp)在支持宽乘法的 x86‑64 构建中按 19 位一组读入，其他构建按 9 位一组。输出按 32 位字从高到低转换到 10⁹ 进制，每个分组只写一次字符串。通用加减和乘法按 32 位字运算，乘加使用 64 位中间值。除数只有一个字时直接长除，多字除数先移位归一化，每步用最高两字估计一个 32 位商字，再校正试商、乘减，必要时加回除数。大规模输入的乘除开销可达二次量级。C++ 的 `to_integer<I>()` 在目标整数类型可表示时返回该值，否则返回 `std::nullopt`。Python 优先直接转换 64 位整数，较大整数通过二进制字节转换，避免浮点精度和十进制转换长度限制。

[左移和右移](../src/arithmetic/integer/shift.cpp)按整字偏移和字内偏移分两步完成。对负数右移时，只要被丢弃的位中有一个非零位，就把剩余的绝对值加一。例如 `-9 >> 2` 得到 `-3`。右移位数超过有效位数时直接返回零或负一。区间运算利用这一取整方向计算下界，对上界先取负、右移再取负。

从 dev12 起，[整数存储](../include/radix/arithmetic/detail/magnitude.hpp)在对象内直接保留 10 个字，其中 8 个字容纳 256 位，另有空间保存进位，高于当前位数的部分始终填零。超过 320 位后扩展到堆，规范化时缩回 10 字以内就回到对象内。复制保留独立所有权，移动后源对象恢复为零。

当两个操作数都在 256 位内时，x86-64 连续执行四次 64 位带进位加法或带借位减法。计算幅值差时，末次借位决定符号。产生借位时再对模 2²⁵⁶ 的差取负，省去预先的幅值比较。加法的末次进位写入第九个字，不需要另行分配。更长的操作数直接把结果写入新缓冲区。

[x86-64 运算](../src/arithmetic/integer/big_int.cpp)可以将两个相邻字作为一个 64 位数处理。加减保留进位或借位，乘法用 128 位中间值。编译器支持宽乘除、两边字数为偶数且除数至少四个字时，长除每步产生一个 64 位商字。最高两字相等时先把试商饱和到最大值，保留试余数的第 65 位，再决定是否下调。仅求余时跳过商的分配与写回。[Python 整除](../src/arithmetic/integer/division.hpp)在结果缓冲中校正符号。

C++ 的 `a.divmod(b)`、`/` 和 `%` 采用向零截断的商。Python 的 `divmod`、`//` 和 `%` 对异号且有余数的情况调整商与余数，保证余数与除数同号。两端都满足 `a = q*b + r`。

[FixedPoint](../include/radix/arithmetic/fixed_point.hpp) 表示 `raw / 2^f`，其中 raw 为有符号 32 位整数，f 取 0 到 31，默认 16。默认范围为 [-32768, 32768 − 2⁻¹⁶]。构造时可传浮点值、通过 `from_raw` 指定原始值、或用 `from_ratio` 从两个 32 位整数直接舍入。乘除和重定标使用 64 位整数中间结果，最接近舍入且中点远离零。乘法和重定标用整数绝对值加半个单位后右移，最后恢复符号。算术要求格式相同，比较可以跨格式进行。C++ 溢出抛出 `std::overflow_error`，除零抛出 `radix::DivisionByZero`。

## Core 与存储

- [types](../include/radix/core/types.hpp) 中的 `Real` 限定 IEEE 754 binary32 和 binary64。`Scalar` 还支持对应的两种复数存储。`Storage` 扩展到 8、16、32、64 位有符号和无符号整数。[traits](../include/radix/core/traits.hpp) 提供位宽、有效位数、边界和累加类型。[constants](../include/radix/core/constants.hpp) 从 C++20 标准库取得指定精度的 π、2π、e、ln 2、√2、无穷大和 NaN。
- [memory](../include/radix/core/memory.hpp) 在乘法前检查元素总数与字节数，确保不超过 `PTRDIFF_MAX`。非空分配的首地址按 64 字节对齐。切片、矩阵各行和外部输入只需满足元素的自然对齐。
- [Buffer](../include/radix/core/buffer.hpp) 固定长度，按长度构造时清零，按视图构造时复制。复制会创建独立存储，移动后源缓冲区为空。`span()` 在左值上创建可写或只读的借用视图。借用方须保证存储在使用期间有效。
- [小块复用](../src/core/memory/pool.cpp)只保留已经释放的 64 字节对齐存储，可容纳最多 8 个双精度或 16 个单精度实数。通常每个线程至多缓存 64 块，按后进先出顺序复用。线程第一次归还小块时登记退出清理，命中时直接读写块计数和指针，缓存满后多余的块立即释放。MinGW 使用模块内共享的 64 个原子指针槽，避开模拟线程局部存储的析构顺序问题。每个缓存最多保留 4 KiB 空闲数据区，缓存满或已关闭时直接释放。仍被持有的结果不计入空闲容量，允许跨线程移交。取得空闲块后会重新开始对象的生命周期。空数组不分配，非 MinGW 构建对 65～65,536 字节的已释放存储按上限为 2 的幂分成十档，每档保留一块，只有实际字节数完全匹配才会复用。十档合计每线程少于 128 KiB。超过 64 KiB 的空闲存储共用一个槽位，同样精确匹配字节数。4 MiB 以内直接缓存，超过 4 MiB 到 16 MiB 时仅保留重复请求的大小，这部分在各线程间共享 32 MiB 额度。命中、替换、显式清理和线程退出都会归还额度。超过 16 MiB 的块直接归还分配器。Windows 为新分配的 4 MiB 以上区域每隔 4096 字节写入一次，减少宽向量首次写入时的缺页开销。可用 `core.cached_bytes()` 查询空闲字节数，`core.clear_cache()` 主动归还空闲存储。升级时请将使用 `Buffer` 的 C++ 代码与库一起重新编译。
- 逐元素运算使用仅限内部的 [BufferAccess](../src/core/memory/buffer_access.hpp) 建立浮点输出，在返回前写满每一个元素，省去预先清零。[ArrayAccess](../src/core/memory/array_access.hpp) 对完整写入的张量和矩阵结果也支持跳过平凡类型的清零。公开的 `Buffer(n)` 和 `Array(shape)` 仍会清零。
- [Matrix](../include/radix/core/matrix.hpp) 在缓冲区上提供行主序二维存储和只读视图。三参数视图要求元素数恰好匹配形状，四参数视图用元素数表示行步长，允许行尾填充。移动后的源矩阵形状为 `0×0`。下标访问不检查边界。

```cpp
#include <radix/core.hpp>

int main() {
    radix::Buffer<double> samples(8);
    samples[0] = radix::constants::pi<double>;
    auto first = samples.span().first(4);
    radix::Buffer<double> copy(first);
    first[0] = 0;
    return radix::memory::is_aligned(copy.data()) && copy[0] != 0 ? 0 : 1;
}
```

| 失败原因 | C++ | Python |
| --- | --- | --- |
| 形状、步长或长度不兼容 | `radix::ShapeError`，继承 `std::invalid_argument` | `core.ShapeError`，继承 `ValueError` |
| 元素数或字节数超出可表示范围 | `radix::SizeOverflowError`，继承 `std::length_error` | `core.SizeOverflowError`，继承 `OverflowError` |
| 分配失败 | `std::bad_alloc` | `MemoryError` |

## Python 数组规则

[转换层](../python/radix/_arrays.py) 处理类型和广播，[绑定层](../bindings/python/elementwise.hpp) 将标量或连续视图交给 C++。纯 Python 的 `int`、`bool`、`float` 走双精度标量路径。NumPy 标量和零维数组先按其格式计算，再转换为 Python `float`。

| 输入组合 | 运算与数组返回精度 |
| --- | --- |
| 所有输入为 `float16` 或 `float32` | `float32` |
| 含 `float64`、更宽实数、布尔或整数 | `float64` |
| 实数接口收到复数、字符串或对象数组 | 抛出 `TypeError` |

整数和更宽的实数转为浮点时可能损失精度。向单精度数组传递 Python 数值标量会提升到双精度，需要保持单精度时可显式传入 `np.float32`。Core 的四种对齐分配接口与 C++ 的 `Array`、`ArrayView` 和 `transform_into` 也支持两种复数格式。复数的运算入口是 `radix.complex` 与 Core 表达式。

Python 的 [BigInt](../bindings/python/numbers.cpp) 与 [FixedPoint](../bindings/python/fixed_point.cpp) 通过 CPython 数值槽调用 C++，值直接构造在 Python 对象中。两种数字均支持绝对值、一元正负号与 `pickle` 往返，定点值保留原有小数位数。

[快速绑定](../bindings/python/fastcall.hpp)直接检查位置参数与关键字。原生类型的连续数组及标量广播可直接调用 C++。[_elementwise.py](../python/radix/_elementwise.py)负责通用提升、广播与表达式记录，[步长适配层](../bindings/python/strided.hpp)借用非连续视图。分离这些入口使 Python 的签名、说明和异常保持一致。`sincos`、`frexp`、`modf` 和 `divmod` 支持成对输出。表达式中相邻、操作数相同的成对指令也能共享一次计算。

## 数值实现

算法假定默认的最近舍入模式，保留次正规数和有符号零。C++ 使用基础算术、位操作与 `frexp`、`ldexp`、`copysign` 等浮点原语。编译时关闭会重新排列补偿表达式的快速数学优化。

### 基础算术

[四则运算](../include/radix/arithmetic.hpp)使用原生浮点指令。标量 `trunc`、`floor`、`ceil` 在 AVX2 后端用指定方向的[硬件舍入](../src/arithmetic/kernels/avx2.cpp)。在 MSVC x64 下，[标量分派](../include/radix/arithmetic/detail/dispatch.hpp)在运行时确认 AVX2 可用后，直接在调用处发出 SSE4.1 舍入指令，省去每个数的一次额外调用。其他编译器继续使用独立编译的内核。`round` 先加上符号与输入相同、绝对值为 0.5 的前一个正浮点数的偏移，再向零截断。在最近舍入、中点取偶的环境下，恰好半整数会远离零，略低于半整数的绝对值仍向下取整。[通用实现](../src/arithmetic/scalar.cpp)直接处理指数和有效数。

[标量取余](../src/arithmetic/kernels/remainder.cpp)先筛掉特殊值及指数相差过大的输入。令 a = |x|、b = |y|，用 FMA 一次求出 a − floor(a/b)·b。a ≥ b 时两输入都是 b 末位间距的整数倍，非负且小于 b 的余数可精确表示。若商向上舍入跨过整数，余数会越界，转用整数有效数分段左移取余。结果恢复 x 的符号，包括负零。两种硬件路径都在初次调用时检查后端能力。

### 极小极大逼近与求值

[系数生成脚本](../accuracy/generate_tables.py) 使用 256 位 MPFR。它把影响舍入的低次项单独保留，针对剩余函数做无权绝对误差的 [Remez 交换](../accuracy/remez.py)。对有 N 个系数的多项式，从 N+1 个切比雪夫极值点出发，用差商求解交错误差方程，再在相邻区间寻找新的误差极值。符号不再交错或迭代未收敛会导致生成失败。接近零时的可去奇点用解析极限处理。

| 目标 | 拟合的余项 | 自变量区间 | 余项系数个数 |
| --- | --- | --- | ---: |
| `sin` | (sin(x)/x − 1 + z/6 − z²/120) / z³ | z = x² ∈ [0, (π/4)²] | 6 |
| `cos` | (cos(x) − 1 + z/2 − z²/24) / z³ | z = x² ∈ [0, (π/4)²] | 6 |
| `atan` | (atan(x)/x − 1 + z/3 − z²/5) / z³ | z = x² ∈ [0, (√2−1)²] | 12 |
| `asin` | (asin(x)/x − 1 − z/6 − 3z²/40) / z³ | z = x² ∈ [0, 1/4] | 16 |
| `exp` | (exp(r) − 1 − r − r²/2) / r³ | r ∈ [−ln 2/64, ln 2/64] | 6 |
| `log` | (log(1+r) − r + r²/2) / r³ | r ∈ [−1/128, 1/128] | 8 |

[系数量化](../accuracy/quantize.py) 从高精度 Remez 解逐项舍入到 binary64 的结果出发。在 257 个切比雪夫极值点上，对每个系数单独调整，目标为最小化 |t³·(f(t)−P(t))| 的峰值，t 为表中的 z 或 r。固定其他系数后，误差是改变量的仿射函数。把斜率统一为负，求上包络与取负下包络的交点，比较交点两侧的相邻 binary64 候选值，仅接受峰值下降的改动。最多扫描四轮，得到离散局部改进。另用均匀网格复测。奇函数还需乘回 x。

[生成结果](../src/elementary/tables/minimax.hpp) 用十六进制常量保存舍入后的 binary64 系数。初始 Remez 解最小化余项的无权绝对误差，离散搜索采用上面的权重。系数的量化、归约、缩放和浮点求值还会引入误差，因此需要独立验证整个函数的 ULP 距离。

[求值器](../src/elementary/kernels/polynomial.hpp) 按 Estrin 方法将相邻系数两两分组，让各组与幂次计算独立进行。8、12 和 16 个系数分别分成两组、三组和四组四项式，再用四次幂及八次幂合并。高位乘积一产生就能用于多项式，残差在最后累加。一般的高低位相乘仍保留规格化步骤。

### 单精度小区间与舍入

单精度标量的 `log`、`log2`、`log10` 从输入位模式提取指数和表索引。指数和尾数可以在同一次按位与运算中分离，表内系数已经包含 2⁻²³ 的缩放。接近 1 时，改用[小区间多项式](../src/elementary/scalar/single/small.hpp)。

- 对数在 1 附近令 t = x − 1，相减精确。`log1p` 和 `expm1` 用 t = x。当 |t| ≤ 2⁻¹⁰ 时，在双精度中计算四次式。三个对数在 x = 1 时直接算得精确的正零。
- `sin`、`tan`、`asin`、`atan` 在 |x| ≤ 2⁻⁵ 时使用七次奇多项式。令 z = x²，并行计算 z² 和 c₃ + z c₅，再补上七次项。
- `log1p` 和 `expm1` 在 |x| ≤ 2⁻²⁵ 时直接返回 x。四个奇函数在 |x| ≤ 2⁻¹⁶ 时也直接返回 x，保留零的符号。其余非零结果均为单精度正规数。
- [误差检查](../accuracy/bounds.py)把级数截断误差、常量误差和非融合运算的舍入误差合在一起，验证相对误差小于 2⁻⁴¹。候选值的双精度尾数低 29 位可确定它离最近单精度中点有多远。[转换前的检查](../src/elementary/scalar/single/common.hpp)在中点两侧各保留 8,192 个双精度间距，进入该范围时用原双精度内核重算。详见[舍入分析](rounding-bounds.md#单精度小区间)。

双精度 `asin`、`acos` 在公共查表区间内，若首轮端点不一致，会把已求出的高位和残差合并，复用原来的中点距离判定。仍不确定时继续加精。超过公共区间时保留半角归约。

### 平方根、指数和对数

C++ [标量入口](../include/radix/elementary.hpp)与数组入口共享后端选择。[单精度标量](../src/elementary/scalar/single/power.cpp)在上述小区间以外也可在双精度中使用较短的级数。对数比较区间两端转换后的单精度结果，指数检查候选值到中点的距离。其余输入沿用双精度路径。浮点分派先检查运行时能力，未选择原生表的调用不会进入单独编译的 FMA 对象。双精度 `log2` 和 `exp2` 的标量首轮判定见[误差界](fused-rounding.md#标量二进制对数与指数)。

支持 FMA3 时，常规输入使用[区间端点判定](../src/elementary/kernels/fused_power.hpp)。四路 AVX2 的对数按 1,024 格归约，`exp` 采用 1,024 格指数表，`exp2`、`expm1` 和 `pow` 采用 512 格指数表。两个端点舍入相同即可返回。AVX2 用四位掩码指明需要标量重算的元素。输入域或缩放范围不满足要求时，`log1p` 和 `pow` 仍可整组回到标量。标量 `exp2` 和 `expm1` 在常规范围内先尝试 1,024 格归约。单精度 `exp`、`exp2` 和正底数 `pow` 根据双精度结果的低 29 位判断是否靠近单精度中点。公式与限制见[端点判定说明](fused-rounding.md)和[数组性能报告](history/comparison-arrays.md)。

以下列出平方根和通用计算路径。禁用 FMA、处理极端输入和高精度重算时仍使用相应的原始表。

- [开方内核](../src/elementary/scalar/sqrt_kernel.hpp) 在 x86-64 上使用 SSE2 标量指令，在具有 Advanced SIMD 的 AArch64 上使用窄向量开方。两者都直接以输入精度舍入，不依赖宽向量分派。其他平台使用逐位开方。它将有效数归约到 `[1,4)`，再逐位生成 24 或 53 位有效数字，使用整数余数确定最终舍入。原生测试每种精度比较 50,000 个随机位模式中的有限非负数。
- [指数内核](../src/elementary/kernels/exp_kernel.hpp) 将 `exp` 和 `expm1` 的输入归约为 `(k + j/32)·ln 2 + r`，其中 `0 ≤ j < 32`。`exp2` 先去除二进制步长，再乘以分段的 ln 2。余量的绝对值约在 ln 2/64 内。用 8 次多项式求值。一次项与平方项可独立计算。先求 r 的高位平方及其舍入残差，再分别把一次和二次增量并入查表值。低位累加归约、平方与两次乘加的残差。`expm1` 在缩放前扣除 2⁻ᵏ，避免在零附近相消。[次正规数处理](../src/elementary/refinement/power_refine.hpp) 直接在最小正次正规数的单位上舍入。高位恰在中点时先验证低位的符号，无法确定则加精。
- 当 |x| ≤ 2⁻⁷（`exp2` 为 2⁻⁶），标量指数函数的步数为零，可以省去查表与缩放。对于 `exp(2⁻⁵³)` 和 `expm1(2⁻⁵²)`，分别截断到一次项和二次项时恰好处于舍入中点，下一项为正。两个入口都取上方相邻值。
- 最近舍入模式下，将步数加上 `0x1.8p52` 即可把它舍入到整数，再减去该常数得到 n。AVX2 路径直接用编码的低 5 位索引两张表，清除低 5 位并左移 47 位得到二进制指数增量。直接加到结果的指数位完成缩放，从 1.0 的位模式减去增量得到 2⁻ᵏ。只在结果可安全缩放时使用，越界时整组调用标量内核。
- [对数内核](../src/elementary/kernels/log_kernel.hpp) 把正数写成 2ᵏm，1 ≤ m < 2。尾数的前 8 个小数位直接给出表索引 i。通常每两个相邻分段共享一个中心，最后两格使用 2 作为中心。表内 j 是 256 除以中心后最接近的整数。归约余量 r = mj/256−1 落在 2⁻⁶⁰ 的网格上，绝对值至多 3/512，可以用一次 FMA 精确计算，也可以分拆尾数后精确求和。
- 对数表把 j 和 −ln(j/256) 的高位放在同一个浮点数里。通过按位掩码取出 j，再相减取出高位。AVX2 每组只需两次 gather，第二次读取对数低位。对数高位是 2⁻³⁶ 的整数倍，和 k·ln 2 的高位能精确相加。标量在 |x−1| < 2⁻⁸ 时直接使用 x−1。`log2` 和 `log10` 用拆分常数换底，保留乘积低位参与中点判定。
- `log1p` 在 |x| ≤ 2⁻⁸ 时直接计算多项式，其余输入保留 1+x 的加法残差。混合两类输入的向量通过掩码选用结果，直接计算时将其余元素清零，避免把极大数送入多项式。
- [幂函数](../src/elementary/scalar/log.hpp) 对正底数计算 exp(y·log(x))。乘积保留高低位，按 ln 2/32 归约后复用补偿指数内核。乘积绝对值不超过 2⁻⁷ 时，标量可跳过指数表。标量和 AVX2 对一般幂都补偿对数三次项，减少 y 放大低位误差的风险。接近最小次正规数的一半时，舍入前的乘积决定是否返回零。有限负底数需要整数指数，用奇偶性确定符号。
- [查找表](../src/core/backend/tables/log_tables.hpp) 在构建前已经生成。修改分段时可用 `python accuracy/generate_tables.py` 重新生成，采用 256 位 MPFR。C++ 内核运行时无需 MPFR。

### 三角和反三角

[标量内核](../src/elementary/scalar/trig.hpp)对极小参数直接返回已知舍入值或使用短级数。启用 FMA 时，[双精度入口](../src/elementary/scalar/native.cpp)在 `2⁻⁷ ≤ |x| < 16` 时优先以 `i/64` 为中心展开正余弦。`tan` 从 `|x| ≥ 2⁻⁷` 开始把 π/1024 网格映射到第一象限，使用 483 格九次多项式和逐格误差界。极点附近、格外或舍入不确定的输入再走 π/512 旋转、补偿除法和加精路径。[半周表](../src/core/backend/tables/circular_table.hpp)保存 512 对正余弦的高低位，共 16 KiB。

FMA 路径在 `|x| < 2²⁰` 时直接消减表格步长的整数倍。普通路径在 `4096 ≤ |x| < 2²⁰` 时先按 π/2 [确定象限](../src/elementary/refinement/reduction.hpp)。达到 2²⁰ 时，[定点归约](../src/elementary/refinement/angle_window.hpp)按每 8 个指数一组，从 [1280 位 2/π 常量](../src/core/numeric/quadrants.hpp)中预先截取三个 64 位字。一个乘积同时给出网格索引和余量，π/512 网格保留 104 位小数，正切的半步网格保留 103 位。无法确定舍入时，仍用 12 个 32 位积字重算象限和余量。

启用 FMA 时，`origin_interval` 计算 `sin`、`cos`、`tan` 的小角度结果和 `atan` 的第一个表格区间。它同时计算两个向外偏移的多项式，利用最后一次 FMA 判断端点能否舍入到同一个值。具体范围和余项见[标量端点误差界](rounding-bounds.md#fma-标量端点)。

零点附近某些输入的三次项恰好接近半个浮点间距。[小角度复核](../src/elementary/refinement/origin.hpp)把非线性修正单独拆成高低位，先从加法残差中减去对应方向的半间距，再加上修正低位。距中点不足以确定方向时，继续执行原有的加精流程。详见[误差界](rounding-bounds.md#零点附近的中点复核)。

[反函数表](../src/elementary/tables/inverse_table.hpp)保存中心值、斜率的高低位和二至九次系数。反正弦和反余弦按 `1−|x|` 的指数分格，越靠近端点，格子越窄。双精度标量 FMA 路径在 `|x| < 63/64` 时直接查表，每格保存独立校验的绝对误差界。反余弦将两个带 π/2 偏移的常数与斜率、系数打包到相邻的两条缓存行。端点附近用半角公式和补偿开方。

`atan` 在 `|x| < 15` 且 `1+|x|` 舍入后小于 16 时，可直接用 256 格反正切表。一般的反正切将绝对值或绝对值之比归约到 `[0,1]`，校正商后按 1/128 等距分段，直接读取带象限偏移的中心值。极小的正比值恰好落在次正规中点时，根据 `atan(r) < r` 选择较小的邻点。

### 自适应舍入

1. 对标量高低位 h、l，用 |h| 的前一个浮点数的指数得到较小的相邻间距。根据各路径的误差界，在中点两侧预留一段距离。仅在区间完全落入同一舍入区时接受 h。
2. 接近中点或归约误差过大时，用[双字 Horner 法](../src/elementary/refinement/refine.hpp) 分别计算奇偶次项。正余弦最多用 14 个修正项，反函数最多 44 个。[指数、对数和幂](../src/elementary/refinement/power_refine.hpp) 用 12 次指数和 14 次对数多项式，另取对数表的第三个分量。重算后仍检查误差界。
3. [六字浮点区间](../src/elementary/refinement/wide.cpp) 从原参数重新计算上下界。只在两端舍入相同时接受。幂函数单独检查可能恰好处于中点的精确二进制有理数。
4. 仍不确定或需要更多角度归约位时，[自适应区间核](../src/elementary/refinement/adaptive.cpp) 用 BigInt 表示定点上下界。起始精度为 128 位，大角度另加保护位。两端舍入不一致则加倍精度重算。运行时不链接 MPFR。

[推导与复核方法](multiword-rounding.md) 针对最近舍入、中点取偶的 binary64 标量。AVX2 的[三角与反三角内核](../src/elementary/kernels/trig_kernel.hpp)对部分路径仍用极小极大多项式和经验保护范围。FMA 版 `atan`、指数、对数和幂可通过掩码只重算不确定的元素，其他路径仍可能整组回退。binary32 转换和向量内核仍需[独立验证](validation.md)。

### 特殊值

| 输入 | 结果 |
| --- | --- |
| 非零有限数除以零 | 按符号返回无穷大 |
| `0/0`、`fmod(x, 0)`、负数开方、负数实对数 | NaN |
| `log(±0)`、`log1p(-1)` | 负无穷大 |
| `pow(x, 0)`、`pow(1, y)` | 1，包括另一参数为 NaN 的情况 |
| `atan2(±0, -0)` | ±π |
| `sin(±∞)`、`cos(±∞)`、`tan(±∞)`、绝对值大于 1 的反正弦和反余弦 | NaN |

## 安装验证

[原生测试](../tests/cpp) 分别链接五个模块。[外部示例](../examples/cpp) 从已安装的 CMake 配置查找库。在仓库根目录完成 README 的安装步骤后，可在 PowerShell 中验证。

```powershell
$prefix = (Resolve-Path build/native/install).Path
cmake -S examples/cpp -B build/consumer "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build build/consumer --config Release
.\build\consumer\Release\radix_example.exe
```

示例会输出 `2 3 4`、大整数、定点结果及实际后端名称。不同编译器或版本请使用不同的安装前缀。
