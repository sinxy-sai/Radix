# Radix 架构与算法

## 依赖关系

```text
Python API → pybind11 ─┐
                       ├── arithmetic ──┐
C++ 应用 ──────────────┤                ├── core
                       └── elementary ──┘
```

| 目标 | 接口与实现 | 职责 |
| --- | --- | --- |
| `radix::core` | [core.hpp](../include/radix/core.hpp) · [src/core](../src/core) | 类型、常量、内存、缓冲区、矩阵存储与错误分类 |
| `radix::arithmetic` | [arithmetic.hpp](../include/radix/arithmetic.hpp) · [src/arithmetic](../src/arithmetic) | 任意精度整数、定点数、浮点四则运算、绝对值、取整、余数 |
| `radix::elementary` | [elementary.hpp](../include/radix/elementary.hpp) · [src/elementary](../src/elementary) | 自研开方、幂、指数、对数、三角和反三角内核 |
| `radix::radix` | [radix.hpp](../include/radix/radix.hpp) | 聚合公共接口及链接依赖 |

两个运算模块独立链接 Core，共享内部的[标量逐元素后端](../src/backend/scalar/elementwise.hpp)。公开函数模板在库内显式实例化为 `float` 和 `double`。标量签名返回相同的实数类型，数组签名接受 `VectorView<T>` 并返回 `Buffer<T>`。二元视图可以等长，也可以有一侧长度为 1，此时另一侧决定结果长度，包括空数组。长度不兼容时抛出 `ShapeError`。

批量计算在 C++ 中遍历连续内存。后端独立于 Python。新增算法先规定标量的定义域和精度，再实现两种精度的批量入口、绑定、独立参考检查和基准用例。

### 专用数组后端

[运行时分派](../src/backend/dispatch.cpp) 在第一次使用时检测 CPU 和操作系统对 AVX2 寄存器的支持。只有 [AVX2 翻译单元](../src/backend/avx2.cpp) 使用专用编译选项。设置进程环境变量 `RADIX_DISABLE_SIMD=1` 或构建选项 `RADIX_ENABLE_SIMD=OFF` 可回退。Python 导入时已经读取了后端名称，环境变量须在导入前设置。

| 批量运算 | 实现 |
| --- | --- |
| `add`、`subtract`、`multiply`、`divide` | 8 个单精度或 4 个双精度元素一组，支持任一侧单元素广播 |
| `abs`、`trunc`、`floor`、`ceil`、`round` | 位掩码、向量舍入和中点修正 |
| `sqrt` | 硬件向量平方根。单个数及不足整组的元素仍走自研逐位开方 |
| `exp`、`exp2` | 每组用 4 个双精度中间值计算，与标量共享系数和归约常量。任一值非有限、指数函数输入绝对值大于 700 或以 2 为底的指数函数输入绝对值大于 1022 时，该组用标量内核计算 |

从借用视图读取时允许首地址未按向量宽度对齐。向量内核只处理完整组，标量循环接管尾部，其余 14 个浮点运算保留标量实现。新数值类型独立于实数数组后端。

### 大整数与定点数

[BigInt](../include/radix/arithmetic/big_int.hpp) 用独立符号位和低位在前的 32 位字数组表示整数。零没有有效字。十进制输入每组最多 9 位，输出反复除以 10⁹。加减使用进位和借位，乘法逐字累积到 64 位中间值。除数只有一个字时直接长除，多字除数使用二进制恢复除法。大规模输入的乘除开销可达二次量级。Python 整数通过二进制字节转换，避免浮点精度和十进制转换长度限制。

C++ 的 `a.divmod(b)`、`/` 和 `%` 采用向零截断的商。Python 的 `divmod`、`//` 和 `%` 对异号且有余数的情况调整商与余数，保证余数与除数同号。两端都满足 `a = q*b + r`。

[FixedPoint](../include/radix/arithmetic/fixed_point.hpp) 表示 `raw / 2^f`，其中 raw 为有符号 32 位整数，f 取 0 到 31，默认 16。默认范围为 [-32768, 32768 − 2⁻¹⁶]。构造时可传浮点值、通过 `from_raw` 指定原始值、或用 `from_ratio` 从两个 32 位整数直接舍入。乘除和重定标使用 64 位整数中间结果，最接近舍入且中点远离零。算术要求格式相同，比较可以跨格式进行。C++ 溢出抛出 `std::overflow_error`，除零抛出 `radix::DivisionByZero`。

## Core 与存储

- [types](../include/radix/core/types.hpp) 中的 `Real` 限定 IEEE 754 binary32 和 binary64。`Scalar` 还支持对应的两种复数存储。[traits](../include/radix/core/traits.hpp) 提供位宽、有效位数、边界和累加类型。[constants](../include/radix/core/constants.hpp) 从 C++20 标准库取得指定精度的 π、2π、e、ln 2、√2、无穷大和 NaN。
- [memory](../include/radix/core/memory.hpp) 在乘法前检查元素总数与字节数，确保不超过 `PTRDIFF_MAX`。非空分配的首地址按 64 字节对齐。切片、矩阵各行和外部输入只需满足元素的自然对齐。
- [Buffer](../include/radix/core/buffer.hpp) 固定长度，按长度构造时清零，按视图构造时复制。复制会创建独立存储，移动后源缓冲区为空。`span()` 在左值上创建可写或只读的借用视图。借用方须保证存储在使用期间有效。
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
| 含复数、字符串或对象数组 | 抛出 `TypeError` |

整数和更宽的实数转为浮点时可能损失精度。向单精度数组传递 Python 数值标量会提升到双精度，需要保持单精度时可显式传入 `np.float32`。Core 的 `zeros` 仍支持两种复数格式。

已对齐的原生字节序 C 连续输入可借用原存储。单元素输入在 C++ 中重复读取。一般多维广播通过 NumPy 推导形状，必要时将广播视图或非连续切片复制成连续数组。数组运算期间释放 GIL，调用方应避免并发修改输入。返回值通过 capsule 持有原生存储，切片可以独立于原始 Python 对象继续使用。

## 数值实现

算法假定默认的最近舍入模式，保留次正规数和有符号零。C++ 使用基础算术、位操作与 `frexp`、`ldexp`、`copysign`、`fma` 等浮点原语。编译时关闭会重新排列补偿表达式的快速数学优化。

### 基础算术

[四则运算](../src/arithmetic/arithmetic.cpp) 使用原生浮点指令。`trunc` 根据指数清除小数位，`floor`、`ceil` 按方向修正，`round` 在半整数处远离零。`fmod` 对规格化的有效数做二进制长除，逐次倍增、消减并恢复符号，避免先求商导致溢出。余数与被除数同号。

### 平方根、指数和对数

- [sqrt](../src/elementary/sqrt.cpp) 将有效数归约到 `[1,4)`，再逐位生成 24 或 53 位有效数字，使用整数余数确定最终舍入。
- [指数内核](../src/elementary/exponential.cpp) 将输入分解为 `k·ln 2 + r`，分段存储 ln 2 以减少抵消误差。用 16 次多项式求 `exp(r) - 1`，再恢复二进制指数。`expm1` 在零附近直接返回小量。
- 对数将输入分为二进制指数和接近 1 的尾数 m，令 `t = (m-1)/(m+1)`，求奇次级数 `2(t + t³/3 + … + t²⁵/25)`。`log1p` 保留 `1+x` 舍入时丢失的低位。
- `pow` 对正底数计算 `exp(y·log(x))`，在对数和乘积中保留高低两部分，并用融合乘加求乘法残差。有限负底数要求有限指数为整数，用奇偶性确定结果符号。零、无穷大、NaN 和常用指数有单独分支。

### 三角和反三角

[角度归约](../src/elementary/reduction.cpp) 将绝对值分解为 `n·π/2 + r`，保留象限和位于 `[-π/4, π/4]` 的余量。普通输入用分段的 π/2 消减。输入达到 2²⁰ 或消减后的余量小于 2⁻²⁷ 时，改用 1280 位 2/π 定点表和整数乘法。先在定点域计算到最近整数的距离，再转换为浮点，避免极小余量在相减时消失。

[三角内核](../src/elementary/trigonometry.cpp) 在归约区间内按 Horner 法求正弦和余弦多项式，按象限交换函数并修正符号。正切只归约一次。`atan` 和 `atan2` 通过倒数与加角公式缩小参数范围，`asin` 和 `acos` 使用自研平方根计算 `√((1-x)(1+x))`，再调用同一个象限判断内核。除开方外的初等函数内部使用双精度，返回时转换为目标精度。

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

[原生测试](../tests/cpp) 分别链接三个模块。[外部示例](../examples/cpp) 从已安装的 CMake 配置查找库。在仓库根目录完成 README 的安装步骤后，可在 PowerShell 中验证。

```powershell
$prefix = (Resolve-Path build/native/install).Path
cmake -S examples/cpp -B build/consumer "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build build/consumer --config Release
.\build\consumer\Release\radix_example.exe
```

示例会输出 `2 3 4`、大整数、定点结果及实际后端名称。不同编译器或版本请使用不同的安装前缀。
