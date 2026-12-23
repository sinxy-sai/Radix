# Radix

Radix 是一个自研的 C++20 数学库。Core 提供数值类型、内存管理与错误处理，初等函数、线性代数和信号处理共享这套基础设施。C++ 只依赖标准库，Python 通过 pybind11 调用同一套内核，用 NumPy 数组传递数据。

**v0.2.0 是一次破坏性更新。** Python 改用 `radix.core`、`radix.elementary`、`radix.linalg` 和 `radix.signal`。C++ 统一入口为 `<radix/radix.hpp>`。旧的顶层函数和 `math.hpp` 已移除。

[架构与扩展约定](docs/architecture.md) · [精度和性能验证](docs/validation.md) · [Python 示例](examples/first_steps.py) · [C++ 示例](examples/cpp/main.cpp)

## 用 Python 运行

需要 Python 3.10 以上和支持 C++20 的编译器。Windows 可安装 Visual Studio 2022 的「使用 C++ 的桌面开发」工作负载。以下命令在源码根目录执行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,accuracy]"
.\.venv\Scripts\python.exe examples/first_steps.py
.\.venv\Scripts\python.exe -m pytest -q tests/python accuracy/test_check.py
```

Linux 和 macOS 将解释器路径换为 `.venv/bin/python`。只需要运行库时可安装 `python -m pip install .`，无需安装 pytest 和 MPFR。修改 C++ 后请重新编译安装扩展。

```python
import numpy as np
from radix import core, elementary, linalg, signal

data = core.zeros(3, dtype=np.float32)
data[:] = [1, 4, 9]
print(core.finfo(data.dtype).digits)               # 24
print(core.constants().pi)                        # 3.141592653589793
print(elementary.sqrt(2))                          # 1.4142135623730951
print(elementary.sqrt(data))                       # [1. 2. 3.]
print(linalg.norm([3, 4]))                         # 5.0

x = [1e16, 1, -1e16]
print(linalg.sum(x))                               # 1.0
print(linalg.dot(x, [1, 1, 1]))                    # 1.0
print(linalg.matmul([x], [[1], [1], [1]])[0, 0])   # 1.0
print(signal.correlate2d([x], [[1, 1, 1]])[0, 1])  # 1.0

spectrum = signal.fft([1, 2, 3, 4])
print(signal.ifft(spectrum).real)                  # [1. 2. 3. 4.]
```

| 接口 | 输入与行为 |
| --- | --- |
| `core.zeros` | 长度或形状元组，默认 `float64`。支持两种实数和两种复数精度，非空数组首地址按 64 字节对齐 |
| `core.finfo`、`core.constants` | 指定 `float32` 或 `float64`，读取 C++ 的精度、累加类型和数学常量 |
| `elementary.sqrt` | 实数标量或任意形状的实数组。保留有符号零，负数返回 NaN |
| `linalg.sum`、`linalg.dot` | 一维实向量，点积要求等长。空向量的结果为零 |
| `linalg.norm` | 先缩放再计算欧氏范数。空向量的结果为零 |
| `linalg.matmul` | 二维实矩阵，形状 `(m,k)` 和 `(k,n)` 得到 `(m,n)` |
| `signal.correlate2d` | 二维互相关。核高和宽均为正奇数，核不翻转，边缘复制，输出同尺寸，保留符号 |
| `signal.fft`、`signal.ifft` | 一维实数或复数，长度为正的 2 的幂。正变换为负指数，逆变换除以长度 |

实数数组支持 `float32` 和 `float64`。Python 整数列表按双精度处理，向量归约返回 Python `float`。FFT 返回 `complex64` 或 `complex128`。类型提升、内存布局及精度限制见[架构文档](docs/architecture.md)。

## 独立构建 C++

需要 CMake 3.21 或更高版本。以下流程不依赖 Python。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DRADIX_BUILD_BENCHMARKS=ON
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/native/install
```

接入 CMake 项目时，可以用 `add_subdirectory(path/to/Radix)` 从源码引入。使用安装版本时，将安装目录加入 `CMAKE_PREFIX_PATH` 并调用 `find_package(Radix 0.2 CONFIG REQUIRED)`。

```cmake
target_link_libraries(my_app PRIVATE radix::radix)
```

也可以按需链接 `radix::core`、`radix::elementary`、`radix::linalg` 或 `radix::signal`。只用底层容器时，引入 `<radix/core.hpp>` 并链接 `radix::core` 即可。其他模块会自动引入 Core 依赖。

```cpp
#include <radix/radix.hpp>

int main() {
    const double a[] = {1, 2, 3, 4};
    const double b[] = {5, 6};
    auto result = radix::linalg::matmul<double>({a, 2, 2}, {b, 2, 1});
    return result(0, 0) == 17 && result(1, 0) == 39 ? 0 : 1;
}
```

## 验证与基准

在已安装 `.[test,accuracy]` 的环境中运行以下命令。性能基准使用上面编译的 Release 可执行文件。

```powershell
.\.venv\Scripts\python.exe accuracy/check.py --json build/reports/accuracy.json
.\.venv\Scripts\python.exe benchmarks/run.py --native build/native/benchmarks/Release/radix_bench.exe --json build/reports/benchmark.json
```

单配置生成器通常将基准程序放在 `build/native/benchmarks/radix_bench`。只测 Python 时省略 `--native`。参数、判定阈值和结果解读见[验证指南](docs/validation.md)。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
