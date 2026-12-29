<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/radix/Radix-Horizontal-Dark.svg">
    <img src="./assets/radix/Radix-Horizontal.svg" width="260" height="88" alt="Radix">
  </picture>
</p>

<p align="center"><strong>面向 C++20 和 Python 的基础数学库</strong></p>

<p align="center">
  <a href="examples/first_steps.py">Python 示例</a> ·
  <a href="examples/cpp">C++ 示例</a> ·
  <a href="docs/architecture.md">架构与算法</a> ·
  <a href="docs/validation.md">验证指南</a> ·
  <a href="docs/release-0.4.0.md">0.4.0 验证报告</a>
</p>

Radix 用同一套 C++ 内核计算标量和数组。你可以直接链接原生库，也可以在 Python 中传入数值、列表或 NumPy 数组。CPU 路径无需第三方数学库。[执行后端](docs/backends.md)涵盖 x86-64、AArch64 和 OpenCL、CUDA、HIP、Metal 设备。

- **数值运算**　基础算术和初等函数支持 `float32`、`float64`、`complex64` 和 `complex128`。实数初等函数会在舍入难以判定时提高计算精度。`sincos`、`divmod`、`frexp` 和 `modf` 共享两个结果的中间量。
- **[线性代数](docs/linalg.md)**　提供实数和复数内积、矩阵乘积，以及实数 LU、Cholesky、QR、对称特征分解、SVD、线性方程求解和最小二乘。CPU 实数向量归约与矩阵乘积在补偿计算无法确定舍入时使用精确累加。
- **数组计算**　逐元素 Python 接口支持 NumPy 广播。在 x86-64 上，Radix 按处理器能力、运算和输入规模选择 AVX2、FMA3 和 AVX-512 内核。AArch64 的部分基础运算和开方支持 NEON，Linux 上还可使用 SVE。其余运算走通用内核。
- **多维计算**　[Tensor](docs/core.md) 支持带类型的表达式、布尔掩码、条件选择和任意轴归约。GPU 支持实数与复数运算、驻留视图、复用输出和二维矩阵乘法。
- **整数与定点数**　`BigInt` 提供任意精度整数运算，`FixedPoint` 用 32 位有符号整数表示二进制定点数。

## Python 快速上手

从源码安装需要 Python 3.10 或更高版本和支持 C++20 的编译器。Windows 可使用 Visual Studio 2022 的“使用 C++ 的桌面开发”工作负载。在已激活的虚拟环境中运行以下命令。

```sh
git clone https://github.com/sinxy-sai/Radix.git
cd Radix
python -m pip install .
```

安装包名为 `radix-math`，导入名为 `radix`。下面的例子对两行数据分别开方，再给每一列加上不同的偏移量。

```python
import numpy as np
from radix import arithmetic, elementary

x = np.array([[1, 4, 9], [16, 25, 36]], dtype=np.float32)
offset = np.array([1, 2, 3], dtype=np.float32)
print(arithmetic.add(elementary.sqrt(x), offset))
# [[2. 4. 6.]
#  [5. 7. 9.]]
```

对主机输入，实数逐元素运算默认将标量和零维结果返回为 Python `float`，其他形状返回 NumPy 数组。实数值输入都是 `float16` 或 `float32` 时，结果使用单精度。掩码和指数不参与数值提升。例如，给 `float32` 数组加上 Python 整数会得到 `float64` 数组。形状无法广播时会抛出 `radix.core.ShapeError`。

### 向量与矩阵

`linalg` 接受一维向量和二维矩阵。点积与矩阵乘积要求内维相等。`solve` 支持一个或多个右端。固定系数矩阵时，先调用 `lu_factor`，后续可重复使用分解。

```python
from radix import linalg

a = [[1, 2], [3, 4]]
x = [3, 4]
print(linalg.sum([1e16, 1, -1e16]))  # 1.0
print(linalg.mean(x))                # 3.5
print(linalg.dot(x, x))              # 25.0
print(linalg.norm(x))                # 5.0
print(linalg.matvec(a, x))           # [11. 25.]
print(linalg.vecmat(x, a))           # [15. 22.]
print(linalg.matmul(a, a))           # [[ 7. 10.]
                                     #  [15. 22.]]
factors = linalg.lu_factor(a)
solution = factors.solve(x)
print(solution)                       # [-2.   2.5]
q, r = linalg.qr(a)
u, s, vt = linalg.svd(a)
d, vectors = linalg.eigh([[2., 1.], [1., 2.]])  # d = [1., 3.]
```

矩形矩阵可用 `linalg.lstsq(a, b)` 求最小二乘解。分解与方程求解使用 CPU，乘积和归约也可在[设备](docs/backends.md)上执行。复数的普通内积和共轭内积分为 `radix.complex.dot` 和 `radix.complex.vdot`。

### 保留微小变化

当 `x` 很小时，先计算 `1 + x` 可能已经丢掉了增量。`log1p` 和 `expm1` 可以直接处理这类输入。

```python
from radix import elementary

x = 1e-20
print(elementary.log(1 + x))                  # 0.0
print(elementary.log1p(x))                    # 1e-20
print(elementary.expm1(elementary.log1p(x)))  # 1e-20
```

### 整数与定点数

需要保留整数或定点语义时，直接使用对应类型的运算符。`arithmetic.add` 等逐元素函数会把输入转换为浮点数。

```python
from radix.arithmetic import BigInt, FixedPoint

n = BigInt("18446744073709551616")
print(n + 1)                           # 18446744073709551617
assert n == BigInt(1) << 64
assert BigInt(-9) >> 2 == -3

gain = FixedPoint.from_ratio(3, 2)     # 默认有 16 个小数位
print(gain.raw)                        # 98304
print(float(gain * FixedPoint(-2)))    # -3.0
print(gain.rescale(8).raw)             # 384
```

`BigInt` 在 Python 中用 `//` 向下取整，在 C++ 中用 `/` 向零截断。Python 和 C++ 都要求移位数非负，右移时向下取整。`FixedPoint` 支持 0 至 31 个小数位，格式不同时需先用 `rescale` 统一。定点运算在中点处向远离零的方向舍入，溢出时抛出异常。

## C++ 集成

独立构建需要 CMake 3.21 或更高版本，无需安装 Python。在仓库根目录运行以下命令，将头文件、静态库和 CMake 配置安装到本地目录。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DRADIX_BUILD_BENCHMARKS=ON
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix build/native/install
```

在应用的 `CMakeLists.txt` 中链接 Radix。配置应用时，将 `CMAKE_PREFIX_PATH` 指向上一步安装目录的绝对路径。

```cmake
find_package(Radix 0.5 CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE radix::radix)
```

C++ 逐元素数组入口接受只读视图，返回拥有存储的 `Buffer<T>`。复用已有输出时可调用 `add_into`、`sqrt_into` 等函数。二元运算要求两个输入等长，或其中一个长度为 1。线性代数的形状、输出和别名规则见[线性代数说明](docs/linalg.md)。

```cpp
#include <radix/radix.hpp>
#include <iostream>

int main() {
    const double x[] = {1, 4, 9};
    const double offset[] = {1};
    auto roots = radix::elementary::sqrt<double>(x);
    auto y = radix::arithmetic::add<double>(roots, offset);
    std::cout << y[0] << ' ' << y[1] << ' ' << y[2] << '\n';  // 2 3 4
}
```

也可通过 `add_subdirectory` 引入源码，按需链接 `radix::core`、`radix::arithmetic`、`radix::elementary`、`radix::linalg`、`radix::gpu` 或 `radix::tensor`。CPU 查询函数 `radix::backend::name()` 和 `radix::backend::cpu_info()` 随 `radix::core` 提供。使用设备数组和执行计划时，链接 `radix::gpu` 或上层的 `radix::tensor`。完整工程见 [examples/cpp](examples/cpp)。

## API 速查

`core` 管理存储、精度与执行策略。`tensor` 提供表达式、执行计划和按轴归约。`arithmetic.where` 根据布尔掩码选择结果，也可用于延迟表达式。Python 安装包附带类型声明，支持检查函数参数、双输出和设备数组。见[接口验证](docs/validation.md#python-接口)。

| 模块 | 用途 | 接口 |
| --- | --- | --- |
| `linalg` | 查询当前可用的矩阵乘法内核 | `gemm_backend` |
| [`core`](docs/core.md) | 对齐数组、形状与类型 | `empty`、`zeros`、`ones`、`full`、`broadcast_shape`、`result_type` |
| `core` | 数值特征、硬件与执行策略 | `finfo`、`constants`、`kernel_for`、`cpu_profile`、`cpu_info`、`thread_limit`、`execution` |
| `core` | 提升、精度与分块 | `precision`、`can_cast`、`astype`、`schedule` |
| `tensor` | 表达式、矩阵乘法与归约 | `dot`、`vdot`、`matvec`、`vecmat`、`matmul`、`lazy`、`plan`、`evaluate`、`fuse`、`sum`、`mean`、`prod`、`min`、`max`、`norm`、`all`、`any` |
| `complex` | 复数运算 | 四则、实部、虚部、共轭、模、相角、开方、幂、指数、对数、三角、双曲及其反函数、点积和矩阵乘法 |
| `gpu` | 设备查询 | `backend_status`、`devices`、`supports`、`explain`、`capabilities` |
| `gpu` | 驻留数组 | `empty`、`zeros`、`ones`、`full`、`asarray`、切片、转置、广播、复制、`Array.numpy`、`synchronize` |
| `core` | 空闲内存 | `cached_bytes`、`clear_cache` |
| `arithmetic` | 整数与定点数 | `BigInt`、`FixedPoint` |
| `arithmetic` | 四则运算、乘后加与余数 | `add`、`subtract`、`multiply`、`divide`、`multiply_add`、`fma`、`fmod`、`floor_divide`、`remainder`、`ieee_remainder`、`divmod` |
| `arithmetic` | 绝对值与取整 | `abs`、`trunc`、`floor`、`ceil`、`round`、`rint` |
| `arithmetic` | 符号、极值与限制范围 | `negate`、`copysign`、`nextafter`、`minimum`、`maximum`、`fmin`、`fmax`、`clip` |
| `arithmetic` | 掩码与选择 | `isfinite`、`isinf`、`isnan`、`signbit`、六种比较、逻辑运算和 `where` |
| `elementary` | 平方根与幂 | `sqrt`、`pow`、`cbrt`、`hypot` |
| `elementary` | 分解与缩放 | `frexp`、`ldexp`、`scalbn`、`modf` |
| `elementary` | 指数与对数 | `exp`、`exp2`、`expm1`、`log`、`log2`、`log10`、`log1p` |
| `elementary` | 三角与反三角 | `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2`、`sincos`、`sinpi`、`cospi` |
| `elementary` | 双曲函数和反函数 | `sinh`、`cosh`、`tanh`、`asinh`、`acosh`、`atanh` |
| [`linalg`](docs/linalg.md) | 向量归约与乘积 | `sum`、`mean`、`dot`、`norm`、`matvec`、`vecmat`、`matmul` |
| `linalg` | 方阵分解与求解 | `lu_factor`、`LUFactor`、`solve`、`inv`、`det`、`slogdet`、`cholesky` |
| `linalg` | 正交分解与最小二乘 | `qr`、`eigh`、`eigvalsh`、`svd`、`svdvals`、`matrix_rank`、`pinv`、`lstsq` |

角度使用弧度，`atan2(y, x)` 先传纵坐标。`round` 在半整数处向远离零的方向舍入。`fmod` 使用向零截断的商，例如 `fmod(-7, 3)` 返回 `-1.0`。

基础浮点运算和初等函数支持复用输出。驻留数组和多输出调用见 [dev19 使用说明](docs/dev19.md)。Python 的 `out=` 接受与结果形状和类型相同、可写、自然对齐的 NumPy 数组，包括转置、反向和带间隔的切片，并返回同一对象。C++ 的 `*_into` 接受对应长度的 `std::span<T>`。输入与输出可以完全重合，无法证明安全的重叠会报错。类型匹配且自然对齐的多维输入可以直接广播。C++ 可用 [`map_into` 和 `transform_into`](docs/core.md) 处理带步长的视图和融合表达式。

```python
import numpy as np
from radix import arithmetic as ar, elementary as el, core

x = np.linspace(0.1, 1, 4096, dtype=np.float32)
y = np.empty_like(x)
el.log(x, out=y)
ar.multiply_add(y, np.float32(2), x, out=y)
print(core.cpu_profile, core.kernel_for("log", x.dtype, x.size))
```

`multiply_add(x, y, z)` 在一趟遍历中完成乘法和加法，乘积与相加结果分别按计算类型舍入。输入均为单精度时，计算类型为单精度。混入 Python 的 `float` 或整数时会提升到双精度。

## 精度与性能

启用自适应舍入的初等函数先估计结果所在的区间。如果区间两端舍入到同一个浮点数，就可以直接返回。难以判断时，内核会保留更多有效位，必要时使用任意精度整数重算。详见 [FMA 端点判定](docs/fused-rounding.md)和[多字浮点与自适应舍入](docs/multiword-rounding.md)。

[单精度扫描](accuracy/sweep32.py)覆盖 23 个一元函数，支持按步长抽查或遍历定义域内全部有限单精度位模式。它用双精度标准库初筛，再用有向 MPFR 复核分歧与舍入中点附近的输入。命令和适用范围见[验证指南](docs/validation.md)。

[当前性能与精度实测](docs/performance.md)分开列出 C++ 标量、数组、Python 调用和矩阵计算，包含编译参数、样本范围与仍落后于对照的项目。

<details>
<summary>历次开发与发布记录</summary>

**0.5.0.dev23** [物理视图与资源生命周期](docs/dev23.md)统一归约和乘积的计划查询，支持广播紧凑传输与主机结果复核。

**0.5.0.dev22** [可复用执行计划](docs/dev22.md)支持不同形状的输出。归约、点积和矩阵乘法能与逐元素表达式共享子图。广播保留中间值的原始形状，GPU 通过动态参数绑定视图，异常复核按页读取原始项。

**0.5.0.dev21** CPU 和 GPU 共用带类型的程序和分块计划。点积、矩阵乘法及精度复核可以直接处理设备视图。用 `tensor.plan` 和 `gpu.plan` 查看执行路径、临时存储和基础回传量。见[执行计划与精度复核](docs/dev21.md)。

**0.5.0.dev20** 统一运算注册与类型推导。GPU 逐元素程序直接读写带步长的视图，多输出共享寄存器，CUDA 可同时使用静态 PTX 和 NVRTC。见[执行架构与精度验证](docs/dev20.md)。

**0.5.0.dev19** 修复混合精度乘后加、延迟表达式的复数类型和复数极值计算，扩展基础运算、实数与复数初等函数以及设备数组。见[调用约定与精度验证](docs/dev19.md)。

**0.5.0.dev18** 引入[设备内存池](docs/backends.md#设备内存池)、分块矩阵乘法、并行点积和设备端舍入复核。Python 标量、连续短数组和 `out=` 可直接进入原生内核。详见[与 dev17、NumPy、CPU 和 GPU 数学库的对照](docs/performance-dev18.md)。

**0.5.0.dev17** 新增[独立的设备后端](docs/backends.md)，统一 C++ 与 Python 的表达式指令、类型提升和补偿舍入。AArch64 支持 NEON 和运行时选择的 SVE。GPU 驱动与真机验证范围见[验证记录](docs/backends.md#验证范围)。

**0.5.0.dev16** 新增[表达式、按轴归约和 GPU 数组](docs/core.md#表达式与归约)，用同一套规则决定计算类型和累加精度。见[与 dev15、NumPy 和 C++ 标准库的对照](docs/performance-dev16.md)。

**0.5.0.dev15** 将多维数组、广播、分配器、临时工作区、执行策略和精度规则集中到 [Core](docs/core.md)。见[与 dev14、NumPy 及 C++ 标准库的对照](docs/performance-dev15.md)。

**0.5.0.dev14** 统一逐元素后端分派，新增 9 个单精度小区间内核和预分配输出。见[与 dev13 及 C++ 标准库的分项对照](docs/performance-dev14.md)。

**0.5.0.dev13** 改进 C++ 标量取整和取余，缩短单精度指数、对数和幂函数的计算，并为双精度 `expm1`、`exp2` 和三角函数增加首轮舍入判定。[浮点性能对照](docs/performance-dev13.md)列出每个运算相对 dev12 和 C++ 标准库的速度、波动及精度检查结果。

大型线性代数运算默认至多使用 8 个参与线程。可在进程启动前设置 `RADIX_NUM_THREADS=1` 以使用单线程。`radix.linalg.gemm_backend()` 返回可用的矩阵乘法内核。支持 AVX-512 时优先使用宽寄存器，其他机器可使用 AVX2 与 FMA3 或标量实现。

[dev12 整库性能汇总](docs/performance-dev12.md)列出 26 个浮点函数、5 项线性代数运算、任意精度整数和定点数的实测结果，分别对照 dev9、dev10、dev11、C++ 标准库、NumPy、OpenBLAS、oneMKL 和 Python 整数实现。

**0.4.0** 将 CPU 特性检测与各模块的专用内核分开。基础算术和初等函数仍共享同一套存储、广播和数组遍历逻辑。C++ 静态库用户升级时请重新编译并链接。

在 Windows x64 上，常规、压力和关闭 FMA 的压力测试合计 2,136,966 个样本。Radix 标量、数组与 MPFR 的舍入结果一致。验证范围和性能对比见 [0.4.0 验证报告](docs/release-0.4.0.md)，各轮优化记录见[历史索引](docs/history/README.md)。实测结果不构成全域正确舍入证明。

</details>

<details>
<summary>查看或切换 SIMD 与 FMA 后端</summary>

| 操作 | SIMD | FMA |
| --- | --- | --- |
| Python 查询 | `radix.core.backend` | `radix.core.fma_enabled` |
| C++ 查询 | `radix::backend::name()` | `radix::backend::fma_enabled()` |
| 启动进程前禁用 | `RADIX_DISABLE_SIMD=1` | `RADIX_DISABLE_FMA=1` |
| 配置 CMake 时禁用 | `-DRADIX_ENABLE_SIMD=OFF` | `-DRADIX_ENABLE_FMA=OFF` |

关闭 SIMD 会同时关闭 FMA。单独关闭 FMA 后仍可使用 AVX2。禁用所有模块的 AVX-512 路径时，在进程启动前设置 `RADIX_DISABLE_AVX512=1`，或在构建时设置 `-DRADIX_ENABLE_AVX512=OFF`。

</details>

## 开发与测试

完成上面的 C++ 构建后，在仓库根目录安装测试依赖并运行快速检查。修改原生代码后，需要重新编译 C++ 目标并重新安装 Python 扩展。

```sh
python -m pip install -e ".[test,accuracy]"
python -m accuracy.verify
```

| 场景 | 命令 |
| --- | --- |
| 日常检查，覆盖 CTest、Python 接口和 186 个固定边界 | `python -m accuracy.verify` |
| 指数、对数与幂专项 | `python -m accuracy.verify focus` |
| 三角与反三角专项 | `python -m accuracy.verify focus --group trig` |
| 线性代数专项 | `python -m accuracy.verify focus --group linalg` |
| 完整验证，包含 MPFR 压力测试和关闭 FMA 的对照 | `python -m accuracy.verify full` |

数据集、精度阈值和基准命令见[验证指南](docs/validation.md)。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
