# Radix 0.2 架构

Radix 按数学领域划分公共接口，按执行策略组织可复用内核。C++ 是运算和数值规则的唯一实现。Python 负责输入转换、模块组织和结果生命周期。测试依赖与运行时依赖分开安装。

## 依赖方向

```text
Python API                   C++ 应用
    │                           │
pybind11                       │
    └─────────────┬─────────────┘
                  │
        ┌─────────┴────────────┐
        │                      │
      linalg ──► elementary   signal
        │            │         │
        └────────────┴────┬────┘
                         core
```

| CMake 目标 | 代码位置 | 责任 |
| --- | --- | --- |
| `radix::core` | [公共接口](../include/radix/core) · [编译实现](../src/core) | 类型、数值特征、常量、内存与缓冲区、矩阵、错误分类 |
| `radix::elementary` | [elementary](../src/elementary) | 标量和批量初等函数，当前为逐位开方 |
| `radix::linalg` | [linalg](../src/linalg) | 向量归约、矩阵乘法，范数复用初等函数的平方根 |
| `radix::signal` | [signal](../src/signal) | 基 2 FFT 和二维互相关 |
| `radix::radix` | [radix.hpp](../include/radix/radix.hpp) | 聚合以上接口与链接依赖 |

[标量后端](../src/backend/scalar/reduction.hpp) 是内部实现，供线性代数和二维互相关共享。`elementary` 表示数学领域，`scalar` 表示 CPU 标量执行方式。后续若出现向量化内核，可将具体 CPU 指令及运行时选择留在 `src/backend`，公共函数签名与 Python 接口不必跟随硬件变化。当前版本仅有可移植的标量实现，编译器可自行优化。

## Core 的职责

独立使用时引入 [radix/core.hpp](../include/radix/core.hpp) 并链接 `radix::core`。模板和编译期常量放在公共头文件中，分配、释放和尺寸检查编译到静态库。Core 只依赖 C++20 标准库。

| 接口 | 使用约定 | 当前使用者 |
| --- | --- | --- |
| [types](../include/radix/core/types.hpp) | `Real` 限定两种实数精度，`Scalar` 还支持对应的复数，`VectorView` 借用连续数据 | 所有算法签名 |
| [traits](../include/radix/core/traits.hpp) | `NumericTraits<T>` 描述位宽、有效位数、数值边界、累加类型和乘积残差策略 | 开方迭代次数、标量累加器 |
| [constants](../include/radix/core/constants.hpp) | 按精度提供 π、2π、e、ln 2、√2、无穷大和 NaN，来源为标准库 | FFT 角步长、开方与范数特殊值 |
| [memory](../include/radix/core/memory.hpp) | 分配与释放配对，在行列乘积及字节数乘法前检查 `PTRDIFF_MAX` 限制 | 缓冲区、矩阵、绑定层 |
| [buffer](../include/radix/core/buffer.hpp) | `Buffer<T>` 管理固定长度的连续存储，按长度构造时清零，按视图构造时复制 | 批量开方、FFT 结果和旋转因子、[Matrix](../include/radix/core/matrix.hpp) |
| [error](../include/radix/core/error.hpp) | 按形状错误和尺寸溢出分类，保留标准异常基类 | 原生调用与 Python 绑定 |

```cpp
#include <radix/core.hpp>

int main() {
    radix::Buffer<double> samples(8);
    samples[0] = radix::constants::pi<double>;
    auto first = samples.span().first(4);  // 借用，可写
    radix::Buffer<double> copy(first);     // 独立存储
    first[0] = 0;
    return radix::memory::is_aligned(copy.data()) && copy[0] != 0 ? 0 : 1;
}
```

非空 `Buffer` 的首地址对齐到 `radix::memory::alignment`（64 字节）。矩阵的每行、切片和借用的外部数组只要求元素的自然对齐。复制缓冲区或矩阵会深拷贝，移动后源缓冲区为空，源矩阵形状为 `0×0`。视图不延长 C++ 对象的生命周期，销毁或替换原分配会使已有视图失效。空缓冲区不分配存储，禁止解引用。

Python 的 [radix.core](../python/radix/core.py) 提供 `zeros`、`finfo` 和 `constants`。后两者默认使用双精度，显式请求单精度时先在 C++ 端按单精度取值，再用 Python 浮点数表示。非空的 `zeros` 与算法数组结果都由原生缓冲区持有，`array.ctypes.data % core.alignment == 0` 可检查起始地址。切片仍可交给标量内核使用。

| 情形 | C++ 异常 | Python 异常 |
| --- | --- | --- |
| 维数、步长、矩阵形状、互相关核尺寸或 FFT 长度不合法 | `radix::ShapeError`，继承 `std::invalid_argument` | `core.ShapeError`，继承 `ValueError` |
| 元素数或字节数超出可表示范围 | `radix::SizeOverflowError`，继承 `std::length_error` | `core.SizeOverflowError`，继承 `OverflowError` |
| 大小合法但分配失败 | `std::bad_alloc` | `MemoryError` |

## 视图与输入转换

- `Real<T>` 约束为 IEEE 754 的 `float` 与 `double`，内核在各自的翻译单元显式实例化。`Complex<T>` 使用 `std::complex<T>`。调用以只读 span 为参数的模板时，可显式指定类型，例如 `radix::linalg::dot<double>(a, b)`。
- `VectorView<T>` 为连续只读 span。`Matrix<T>` 持有行主序存储，`MatrixView<T>` 借用内存，调用方负责生命周期。`view()` 禁止在临时矩阵上调用。矩阵构造时检查尺寸溢出，元素访问不重复检查下标。
- 三参数视图要求存储大小恰好等于行数乘列数。四参数视图允许行间有填充，`row_stride` 的单位是元素，且必须大于等于列数。暂不支持负步长或列间隔。
- [Python 转换层](../python/radix/_arrays.py) 将列表、元组、NumPy 数组规范为对齐的 C 连续数组。已满足条件的输入借用原内存，非连续切片、非原生字节序和未对齐缓冲区会按需复制。
- [绑定层](../bindings/python/arrays.hpp) 禁止 pybind11 隐式降精度。数组运算在释放 GIL 后执行，调用期间不要从其他线程修改输入。结果通过 capsule 持有 C++ 容器，切片在原始 Python 对象销毁后仍可使用。

```cpp
// 每行有两个有效元素，第一行末尾的 99 是填充。
const float storage[] = {1, 2, 99, 3, 4};
const radix::MatrixView<float> a(storage, 2, 2, 3);
auto result = radix::linalg::matmul(a, a);  // [[7,10],[15,22]]
```

| Python 输入 | 实数计算接口的输入和输出精度 | FFT 输出 |
| --- | --- | --- |
| `float16` 或 `float32` | `float32` | `complex64` |
| `float64`、整数、布尔值 | `float64` | `complex128` |
| `complex64`、`complex128` | 拒绝，避免静默丢弃虚部 | 分别保持对应复数精度 |

双输入运算只在两者都是不超过 32 位的实浮点数组时选单精度。Python 浮点数列表通常推断为双精度。NumPy 更宽的浮点类型会转换为双精度，大整数和更宽的数值可能损失精度。向量归约和标量开方返回 Python `float`，保留所选计算精度的舍入结果。

## 数值约定

1. 开方先将有效数归约到 `[1,4)`，指数调整为偶数，再逐位生成 24 或 53 位有效数字，用整数余数确定最终舍入。`sqrt(-0)` 保留负号，负数返回 NaN。
2. 求和、点积、矩阵乘法和互相关共享 Neumaier 补偿累加器。单精度乘数先提升为双精度并累加，最后转回单精度。双精度用 `std::fma(a,b,-product)` 补偿乘积的舍入残差。乘积溢出、下溢以及极端相消仍可能损失信息。不可开启会重排补偿表达式的 fast-math。
3. 范数按最大绝对值缩放后再平方。含无穷大的向量返回正无穷大，其余含 NaN 的向量返回 NaN。
4. 每个矩阵元素沿相同内维度顺序累加。按 32 列分块只改变访存方式。二维互相关以行优先顺序遍历核，复制边界。
5. FFT 采用位反转与迭代蝶形，旋转因子用标准库正余弦函数计算。正变换不归一化，逆变换除以长度。只接受长度为正的 2 的幂。

## 新算法的接入顺序

以未来的 `sin` 和 `cos` 为例，先在 `elementary.hpp` 规定输入、输出和特殊值，再在 `src/elementary/` 共享参数约减及逼近代码。把通用计算策略移入内部后端时，保留不依赖特定指令集的参考路径。每个新接口同时提供两种精度的实例化、数组绑定、独立参考验证和性能样本。

未来的基础算术、数值分析、统计、几何与优化模块在首个实际算法落地时增加。通过 CMake 目标表达依赖，避免核心类型反向引用高层算法。`src/` 内部头文件不参与安装。

## 构建验证

[原生测试](../tests/cpp) 分别链接四个模块，以便发现缺失依赖。[外部示例](../examples/cpp) 通过安装后的 CMake 配置使用 Radix。在仓库根目录完成 README 的安装步骤后，可在 PowerShell 验证。

```powershell
$prefix = (Resolve-Path build/native/install).Path
cmake -S examples/cpp -B build/consumer "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build build/consumer --config Release
.\build\consumer\Release\radix_example.exe
```

示例输出 `17 39`。不同编译器的构建请放在不同目录，旧版本的安装前缀也应与本版分开。
