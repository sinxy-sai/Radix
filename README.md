# Radix

Radix 是用 C++20 实现的底层数学库。Python 通过 pybind11 调用同一套标量和数组内核，NumPy 负责输入转换、形状广播与结果视图。

**0.4.0.dev9 为开发版。** 支持任意精度整数、二进制定点数和 26 个实数函数。15 个双精度标量函数使用自适应舍入，覆盖三角、反三角、指数、对数和幂。支持 FMA3 时，指数、对数和幂先检查[误差区间的两个端点](docs/fused-rounding.md)。难以判定的输入继续用[双字、六字及 BigInt 区间](docs/multiword-rounding.md)重算。

[与 dev7、dev8 及 C++ 标准库对比](docs/comparison-fused.md) · [架构与算法](docs/architecture.md) · [精度和性能验证](docs/validation.md) · [Python 示例](examples/first_steps.py) · [C++ 示例](examples/cpp/main.cpp)

## 运算范围

| 模块 | 用途 | 函数 |
| --- | --- | --- |
| `core` | 对齐数组、数值特征、常量 | `zeros`、`finfo`、`constants` |
| `arithmetic` | 整数和定点数类型 | `BigInt`、`FixedPoint` |
| `arithmetic` | 四则运算与余数 | `add`、`subtract`、`multiply`、`divide`、`fmod` |
| `arithmetic` | 绝对值和取整 | `abs`、`trunc`、`floor`、`ceil`、`round` |
| `elementary` | 平方根和幂 | `sqrt`、`pow` |
| `elementary` | 指数与对数 | `exp`、`exp2`、`expm1`、`log`、`log2`、`log10`、`log1p` |
| `elementary` | 三角和反三角 | `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2` |

26 个浮点运算都支持 `float32` 和 `float64`。角度使用弧度，`atan2(y, x)` 先传纵坐标。`round` 在半整数处向远离零的方向舍入，`fmod` 取截断商的余数。定义域外的实数结果通常为 NaN，浮点除零遵循 IEEE 754。

## Python

需要 Python 3.10 以上和支持 C++20 的编译器。Windows 可安装 Visual Studio 2022 的「使用 C++ 的桌面开发」工作负载。在源码根目录运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,accuracy]"
.\.venv\Scripts\python.exe examples/first_steps.py
.\.venv\Scripts\python.exe -m pytest -q tests/python accuracy/test_check.py
```

Linux 和 macOS 将解释器路径换为 `.venv/bin/python`。只需使用库时可安装 `python -m pip install .`。修改 C++ 后需要重新构建扩展。

```python
import numpy as np
from radix import arithmetic, core, elementary

x = core.zeros((2, 3), np.float32)
x[:] = [[1, 4, 9], [16, 25, 36]]
roots = elementary.sqrt(x)
print(arithmetic.add(roots, np.array([1, 2, 3], np.float32)))
# [[2. 4. 6.]
#  [5. 7. 9.]]

print(arithmetic.round([-1.5, 1.5]))         # [-2.  2.]
print(arithmetic.fmod(-7, 3))               # -1.0
print(elementary.pow(-2, 3))                # -8.0
print(elementary.log2(1024))                # 10.0
print(elementary.sin(core.constants().pi/2))  # 1.0
print(elementary.expm1(elementary.log1p(1e-20)))  # 1e-20
```

在浮点函数中，Python 数值标量和零维数组得到 Python `float`，其他输入得到 NumPy 数组。只有全部输入都是 `float16` 或 `float32` 时才使用单精度，其余实数输入转为双精度。二元运算支持 NumPy 广播，形状冲突会抛出 `core.ShapeError`。

### 整数与定点数

用下面两个标量类型的运算符保留整数和定点语义。普通 `arithmetic.add` 等函数仍按浮点数计算。

```python
from radix.arithmetic import BigInt, FixedPoint

n = BigInt("18446744073709551616")
print(n * n)                       # 340282366920938463463374607431768211456
print(int(BigInt(-7) // 3))        # -3
print(int(BigInt(-7) % 3))         # 2

gain = FixedPoint.from_ratio(3, 2) # 默认 16 位小数
print(gain.raw)                    # 98304
print(float(gain * FixedPoint(-2)))  # -3.0
print(gain.rescale(8).raw)         # 384
```

`BigInt` 使用动态存储，支持带符号的加、减、乘、整数除法、余数、比较和十进制转换。Python 的 `//` 向下取整，C++ 的 `/` 向零截断。定点数用有符号 32 位原始值和 0 至 31 个小数位。格式不同的操作数需先显式 `rescale`。中点向远离零的方向舍入，溢出抛出 `OverflowError`，整数和定点除零抛出 `ZeroDivisionError`。

### SIMD 和 FMA

通过 `radix.core.backend` 或 C++ 的 `radix::backend::name()` 查看可用的数组后端。支持 AVX2 的 x86-64 构建可对除 `fmod` 外的 25 个浮点运算使用向量内核。特殊输入所在的分组、数组尾部和其他架构使用标量路径。启动进程前设置 `RADIX_DISABLE_SIMD=1` 可强制使用标量。构建时指定 `-DRADIX_ENABLE_SIMD=OFF` 可完全排除 AVX2 源文件。

在支持 AVX2 和 FMA3 的 x86-64 机器上，Radix 会自动启用融合乘加。通过 `radix.core.fma_enabled` 或 C++ 的 `radix::backend::fma_enabled()` 可查询实际状态。启动前设置 `RADIX_DISABLE_FMA=1` 可以保留 AVX2 并单独关闭 FMA。构建时也可指定 `-DRADIX_ENABLE_FMA=OFF`。关闭 SIMD 会同时关闭 FMA。

## 独立构建 C++

需要 CMake 3.21 或更高版本，原生库只依赖 C++ 标准库。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DRADIX_BUILD_BENCHMARKS=ON
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/native/install
```

可以通过 `add_subdirectory(path/to/Radix)` 从源码引入，也可以把新的安装前缀加入 `CMAKE_PREFIX_PATH` 后使用已安装的包。升级时请用新的安装目录，避免旧版头文件残留。

```cmake
find_package(Radix 0.4 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE radix::radix)
```

可独立链接 `radix::core`、`radix::arithmetic` 或 `radix::elementary`。批量调用接受只读视图并返回拥有存储的 `Buffer<T>`。

```cpp
#include <radix/radix.hpp>

int main() {
    const double x[] = {1, 4, 9};
    const double offset[] = {1};
    auto roots = radix::elementary::sqrt<double>(x);
    auto y = radix::arithmetic::add<double>(roots, offset);
    return radix::elementary::log2(y[2]) == 2 ? 0 : 1;
}
```

## 精度与性能

安装测试依赖并完成上面的 Release 构建后，按需选择一个级别。默认运行快速检查，完整压力测试只在 `full` 中执行。

```powershell
.\.venv\Scripts\python.exe -m accuracy.verify
.\.venv\Scripts\python.exe -m accuracy.verify focus
.\.venv\Scripts\python.exe -m accuracy.verify full
```

以下命令可以分别检查误差预算、生成精度报告和测量耗时。

```powershell
.\.venv\Scripts\python.exe -m accuracy.bounds
.\.venv\Scripts\python.exe accuracy/check.py --json build/reports/accuracy.json
.\.venv\Scripts\python.exe -m benchmarks.compare --native build/native/benchmarks/Release/radix_compare.exe --json build/reports/compare.json
.\.venv\Scripts\python.exe benchmarks/run.py --native build/native/benchmarks/Release/radix_bench.exe --json build/reports/benchmark.json
```

单配置生成器通常将原生基准程序放在 `build/native/benchmarks/radix_bench`。误差阈值、输入选取和耗时范围见[验证指南](docs/validation.md)。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
