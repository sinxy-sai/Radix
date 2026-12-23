# Radix

Radix 是用 C++20 实现的底层数学库。Python 通过 pybind11 调用同一套标量和数组内核，NumPy 负责输入转换、形状广播与结果视图。

**v0.3.0 聚焦实数基础运算与初等函数。** 本版移除了 `linalg` 和 `signal`，不提供旧接口的兼容层。Core 保留通用容器、内存管理、类型和常量。

[架构与算法](docs/architecture.md) · [精度和性能验证](docs/validation.md) · [Python 示例](examples/first_steps.py) · [C++ 示例](examples/cpp/main.cpp)

## 运算范围

| 模块 | 用途 | 函数 |
| --- | --- | --- |
| `core` | 对齐数组、数值特征、常量 | `zeros`、`finfo`、`constants` |
| `arithmetic` | 四则运算与余数 | `add`、`subtract`、`multiply`、`divide`、`fmod` |
| `arithmetic` | 绝对值和取整 | `abs`、`trunc`、`floor`、`ceil`、`round` |
| `elementary` | 平方根和幂 | `sqrt`、`pow` |
| `elementary` | 指数与对数 | `exp`、`exp2`、`expm1`、`log`、`log2`、`log10`、`log1p` |
| `elementary` | 三角和反三角 | `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2` |

所有 26 个运算都支持 `float32` 和 `float64`。角度使用弧度，`atan2(y, x)` 先传纵坐标。`round` 在半整数处向远离零的方向舍入，`fmod` 取截断商的余数。定义域外的实数结果通常为 NaN，浮点除零遵循 IEEE 754。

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

Python 数值标量和零维数组得到 Python `float`，其他输入得到 NumPy 数组。只有全部输入都是 `float16` 或 `float32` 时才使用单精度，其余实数输入转为双精度，整数也按浮点数计算。二元运算支持 NumPy 广播，形状冲突会抛出 `core.ShapeError`。详见[类型与特殊值规则](docs/architecture.md)。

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
find_package(Radix 0.3 CONFIG REQUIRED)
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

```powershell
.\.venv\Scripts\python.exe accuracy/check.py --json build/reports/accuracy.json
.\.venv\Scripts\python.exe benchmarks/run.py --native build/native/benchmarks/Release/radix_bench.exe --json build/reports/benchmark.json
```

单配置生成器通常将原生基准程序放在 `build/native/benchmarks/radix_bench`。误差阈值、输入选取和耗时范围见[验证指南](docs/validation.md)。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
