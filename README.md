# Radix

Radix 是一个可以从 Python 调用的 C++20 数学库。平方根、向量归约、矩阵乘法、二维互相关和基 2 FFT 都在本仓库的 C++ 源码中实现。核心库仅依赖 C++ 标准库，可独立使用。Python 通过 pybind11 调用同一套内核，NumPy 负责数组存储和类型转换。

## 在 Python 中使用

首次安装需要 Git、Python 3.10 或更高版本，以及支持 C++20 的编译器。Windows 可用 Visual Studio 2022 的「使用 C++ 的桌面开发」工作负载。在 PowerShell 中运行以下命令。

```powershell
git clone https://github.com/sinxy-sai/Radix.git
Set-Location Radix
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

已有项目环境时，在仓库根目录运行示例和测试。

```powershell
.\.venv\Scripts\python.exe .\examples\first_steps.py
.\.venv\Scripts\python.exe -m pytest -q
```

Linux 和 macOS 可用 `.venv/bin/python` 替换上述解释器路径。在编辑器中选择这个项目的虚拟环境。安装包名为 `radix-math`，导入名为 `radix`。修改 C++ 代码后，需要重新运行安装命令来编译扩展。

```python
import radix

print(radix.sqrt(2))                        # 1.4142135623730951
print(radix.sum([1e16, 1, -1e16]))         # 1.0
print(radix.dot([1, 2, 3], [4, 5, 6]))     # 32.0
print(radix.norm([3, 4]))                   # 5.0
print(radix.matmul([[1, 2]], [[3], [4]]))  # [[11.]]

x = [1, 2, 3, 4]
spectrum = radix.fft(x)
print(radix.ifft(spectrum).real)            # [1. 2. 3. 4.]
```

## 从点积到图像滤波

下面这个例子对每个位置取 3×3 邻域，逐项乘以权重再求和。中心像素的响应为 `4 × 110 − 165 − 110 − 175 − 110 = −120`。如果要显示边缘强度，可以在显示时再取绝对值。

```python
import radix

gray = [[110, 165, 165],
        [110, 110, 175],
        [110, 110, 110]]
kernel = [[ 0, -1,  0],
          [-1,  4, -1],
          [ 0, -1,  0]]
response = radix.correlate2d(gray, kernel)
print(response[1, 1])  # -120.0
```

## 计算规则与源码

| Python 接口 | 行为 | C++ 实现 |
| --- | --- | --- |
| `sqrt(x)` | 标量平方根。保留负零，负数返回 NaN | [逐位开方](src/scalar.cpp) |
| `sum(x)`、`dot(a, b)` | 一维向量。使用 Neumaier 补偿求和，点积要求等长 | [向量归约](src/linalg.cpp) |
| `norm(x)` | 欧氏范数。先按最大绝对值缩放，再平方、累加、开方 | [向量归约](src/linalg.cpp) |
| `matmul(a, b)` | 二维矩阵相乘，形状为 `(m,k)` 和 `(k,n)`，返回 `(m,n)` | [按行遍历](src/linalg.cpp) |
| `correlate2d(image, kernel)` | 二维单通道互相关。核的高和宽均为正奇数，保持核方向，边界复制最近像素，输出尺寸不变 | [二维滤波](src/linalg.cpp) |
| `fft(x)`、`ifft(x)` | 一维实数或复数输入，长度为 1、2、4、8 等 2 的幂。正变换使用负指数，逆变换除以长度 | [位反转与蝶形运算](src/signal.cpp) |

实数向量和矩阵按 `float64` 计算。FFT 使用 `complex128`，旋转因子由标准库的 `sin` 和 `cos` 产生。大整数转换为双精度浮点数可能丢失精度。补偿求和可减少累加误差，乘法本身仍受浮点精度和范围限制。

绑定接受列表、元组和 NumPy 数组。类型、对齐和行主序布局符合要求的数组可直接读取，其余输入按需转换。计算期间会释放 Python GIL，请勿在其他线程中同时改写输入数组。函数不会就地修改输入，矩阵和频谱结果以 NumPy 数组返回。

## 单独使用 C++

需要 CMake 3.20 以上。此构建路径无需安装 Python、NumPy 或 pybind11。

```powershell
cmake -S . -B build/msvc -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/msvc --config Release
ctest --test-dir build/msvc -C Release --output-on-failure
cmake --install build/msvc --config Release --prefix build/install
```

在自己的 CMake 项目中用 `add_subdirectory(path/to/Radix)` 引入，或在配置时设置 `CMAKE_PREFIX_PATH` 为安装目录并调用 `find_package(Radix CONFIG REQUIRED)`。两种方式都通过 `target_link_libraries(my_app PRIVATE radix::radix)` 链接。

```cpp
#include <radix/math.hpp>
#include <iostream>

int main() {
    const double a[] = {1, 2, 3, 4};
    const double b[] = {5, 6};
    const auto c = radix::matmul({a, 2, 2}, {b, 2, 1});
    std::cout << c(0, 0) << ' ' << c(1, 0);  // 17 39
}
```

[公共头文件](include/radix/math.hpp) 中的 `VectorView` 和 `MatrixView` 只借用连续内存，数据的生命周期应覆盖整个调用。矩阵按行主序存放，元素下标从零开始且不做越界检查。计算返回的 `Matrix` 持有结果，可以通过 `.view()` 传给下一步运算。

## 如何验证

- [C++ 测试](tests/native.cpp) 将自写平方根与 `std::sqrt` 逐值比较，覆盖极值、次正规数和 50,000 个随机位模式，同时验证向量、矩阵、滤波及频谱结果。
- [Python 测试](tests/test_radix.py) 使用标准库和 NumPy 作为参考，覆盖 2 的幂附近的舍入、极端数量级、非连续输入、空矩阵、结果内存生命周期、错误参数和 FFT 往返。

## 许可证

Radix 采用 [MIT 许可证](LICENSE)。
