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
  <a href="docs/comparison-fused.md">性能实测</a>
</p>

Radix 用同一套 C++ 内核计算标量和数组。你可以直接链接原生库，也可以在 Python 中传入数值、列表或 NumPy 数组。原生库只依赖 C++ 标准库。

- **浮点运算**　26 个实数函数支持 `float32` 和 `float64`。其中 15 个双精度初等函数采用自适应舍入，在结果接近舍入中点时按需提高计算精度。
- **数组计算**　Python 接口支持 NumPy 广播。在支持 AVX2 和 FMA3 的 x86-64 处理器上，Radix 会自动选择对应内核。其他平台使用标量实现。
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

标量和零维数组返回 Python `float`。其他输入返回 NumPy 数组。只有所有输入都是 `float16` 或 `float32` 时，结果才使用单精度。例如，给 `float32` 数组加上 Python 整数会得到 `float64` 数组。形状无法广播时会抛出 `radix.core.ShapeError`。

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

gain = FixedPoint.from_ratio(3, 2)     # 默认有 16 个小数位
print(gain.raw)                        # 98304
print(float(gain * FixedPoint(-2)))    # -3.0
print(gain.rescale(8).raw)             # 384
```

`BigInt` 在 Python 中用 `//` 向下取整，在 C++ 中用 `/` 向零截断。`FixedPoint` 支持 0 至 31 个小数位，格式不同时需先用 `rescale` 统一。定点运算在中点处向远离零的方向舍入，溢出时抛出异常。

## C++ 集成

独立构建需要 CMake 3.21 或更高版本，无需安装 Python。在仓库根目录运行以下命令，将头文件、静态库和 CMake 配置安装到本地目录。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DRADIX_BUILD_BENCHMARKS=ON
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix build/native/install
```

在应用的 `CMakeLists.txt` 中链接 Radix。配置应用时，将 `CMAKE_PREFIX_PATH` 指向上一步安装目录的绝对路径。

```cmake
find_package(Radix 0.4 CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE radix::radix)
```

数组入口接收只读视图，返回持有结果内存的 `Buffer<T>`。二元运算要求两个输入等长，或其中一个长度为 1。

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

也可通过 `add_subdirectory` 引入源码，按需链接 `radix::core`、`radix::arithmetic` 或 `radix::elementary`。完整工程见 [examples/cpp](examples/cpp)。

## API 速查

| 模块 | 用途 | 接口 |
| --- | --- | --- |
| `core` | 对齐数组、数值特征与常量 | `zeros`、`finfo`、`constants` |
| `arithmetic` | 整数与定点数 | `BigInt`、`FixedPoint` |
| `arithmetic` | 四则运算与余数 | `add`、`subtract`、`multiply`、`divide`、`fmod` |
| `arithmetic` | 绝对值与取整 | `abs`、`trunc`、`floor`、`ceil`、`round` |
| `elementary` | 平方根与幂 | `sqrt`、`pow` |
| `elementary` | 指数与对数 | `exp`、`exp2`、`expm1`、`log`、`log2`、`log10`、`log1p` |
| `elementary` | 三角与反三角 | `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2` |

角度使用弧度，`atan2(y, x)` 先传纵坐标。`round` 在半整数处向远离零的方向舍入。`fmod` 使用向零截断的商，例如 `fmod(-7, 3)` 返回 `-1.0`。

## 精度与性能

Radix 先估计结果所在的区间。如果区间两端舍入到同一个浮点数，就可以直接返回。难以判断时，内核会保留更多有效位，必要时使用任意精度整数重算。详见 [FMA 端点判定](docs/fused-rounding.md)和[多字浮点与自适应舍入](docs/multiword-rounding.md)。

开发版 **0.4.0.dev18** 在 1,472,000 个双精度压力样本和 109,349 个含特殊值或边界值的测试数组上，标量和数组结果均与 MPFR 一致。另对单精度 `log` 检查了 1 附近直接计算区间内全部 98,305 个输入，以及筛选出的 3,497 个舍入难例。样本检查不能证明全域正确舍入。

在 Ryzen 7 7840HS、MSVC Release、AVX2 和 FMA3 环境下，主测的 162 个数组数学配置按配对耗时中位数均快于使用同类结果缓冲区的 C++ 标准库循环。常规单精度 `log` 从长度 6 到 4,097 的 31 个测点，耗时比的几何平均比 dev17 低 8.6%，比标准库低 45.4%。轮换特殊值的 17 个测点比 dev17 低 21.3%。长度 4,096 的十五项双精度运算整体与 dev17 接近，比标准库少用 59.1% 的时间。

同时保留 32 份长度 2 的单精度 `log` 结果时，常规输入在四种测量下比标准库少用 10.8%～13.9% 的时间。相对 dev17，固定输入下快 1.0%，换输入后慢 3.0%，波动仍在。逐次释放时，长度 3～5 的常规单精度 `log` 也比 dev17 慢。使用静态库的 C++ 调用方升级时请重新编译并链接。

详见 [dev18 特殊值与数组对数](docs/comparison-log-repair.md)、[dev17 小块缓存与极短数组](docs/comparison-small-cache.md)、[dev16 极短数组与结果保留](docs/comparison-retained-buffers.md)、[dev15 分配与尾部处理](docs/comparison-allocation.md)、[dev14 极短数组与回退排查](docs/comparison-tiny-arrays.md)和 [dev13 短数组与反三角函数](docs/comparison-short-arrays.md)。标量测试见 [dev11 连续调用报告](docs/comparison-throughput.md)和 [dev10 延迟报告](docs/comparison-scalar.md)。

<details>
<summary>查看或切换 SIMD 与 FMA 后端</summary>

| 操作 | SIMD | FMA |
| --- | --- | --- |
| Python 查询 | `radix.core.backend` | `radix.core.fma_enabled` |
| C++ 查询 | `radix::backend::name()` | `radix::backend::fma_enabled()` |
| 启动进程前禁用 | `RADIX_DISABLE_SIMD=1` | `RADIX_DISABLE_FMA=1` |
| 配置 CMake 时禁用 | `-DRADIX_ENABLE_SIMD=OFF` | `-DRADIX_ENABLE_FMA=OFF` |

关闭 SIMD 会同时关闭 FMA。单独关闭 FMA 后仍可使用 AVX2。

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
| 完整验证，包含 MPFR 压力测试和关闭 FMA 的对照 | `python -m accuracy.verify full` |

数据集、精度阈值和基准命令见[验证指南](docs/validation.md)。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
