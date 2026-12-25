# Radix Core

Core 提供数组存储、视图、遍历、数值类型和执行策略。C++ 通过 `#include <radix/core.hpp>` 和 CMake 目标 `radix::core` 使用，Python 通过 `from radix import core` 使用。调用算术或初等函数时还要链接相应模块。

## 代码放在哪里

| 功能 | 公共接口与模板 | 编译实现 |
| --- | --- | --- |
| 存储 | [allocator](../include/radix/core/allocator.hpp)、[memory](../include/radix/core/memory.hpp)、[buffer](../include/radix/core/buffer.hpp)、[workspace](../include/radix/core/workspace.hpp) | [memory](../src/core/memory) 包含对齐分配、缓存、工作区和内部所有权转移 |
| 数组 | [array](../include/radix/core/array.hpp)、[view](../include/radix/core/view.hpp)、[matrix](../include/radix/core/matrix.hpp) | [array](../src/core/array) 校验形状、步长、偏移和重叠 |
| 遍历 | [shape](../include/radix/core/shape.hpp)、[strides](../include/radix/core/strides.hpp)、[broadcast](../include/radix/core/broadcast.hpp)、[iterator](../include/radix/core/iterator.hpp) | [iterator.cpp](../src/core/array/iterator.cpp) 合并相邻轴、划分任务和整理分块 |
| 执行 | [execution](../include/radix/core/execution.hpp)、[backend](../include/radix/core/backend.hpp) | [execution](../src/core/execution) 管理线程预算与任务，[backend](../src/backend) 检测 CPU 并分派内核 |
| 类型 | [types](../include/radix/core/types.hpp)、[traits](../include/radix/core/traits.hpp)、[precision](../include/radix/core/precision.hpp)、[constants](../include/radix/core/constants.hpp)、[error](../include/radix/core/error.hpp) | [numeric](../src/core/numeric) 处理提升、累加精度和实数转换 |

安装包只公开 `include/radix`。需要由调用方实例化的数组类型、表达式和编译期常量放在头文件中。形状计算、遍历计划、内存管理、调度和 CPU 检测由库编译。绑定通过 [strided.hpp](../bindings/python/strided.hpp) 把 NumPy 的字节步长换成元素步长。

## C++ 数组与视图

```cpp
#include <radix/core.hpp>
#include <radix/arithmetic.hpp>
#include <numeric>

int main() {
    radix::Array<double> x({3, 1}), y({4}), out({3, 4});
    std::iota(x.span().begin(), x.span().end(), 1.);
    std::iota(y.span().begin(), y.span().end(), 10.);
    auto reversed = y.view().slice(-1, 3, 4, -1);
    radix::map_into(out.view(), radix::arithmetic::add_into<double>, x.view(), reversed);
    if (out.view().at({0, 0}) != 14.) return 1;

    radix::transform_into(out.view(), [](double a, double b) {
        return (a - b) * (a + b);
    }, x.view(), reversed);
    return out.view().at({0, 0}) == -168. ? 0 : 1;
}
```

- `Array<T>` 持有行主序数据，按形状构造时值初始化，复制后数据独立。零维 `{}` 有一个元素，有零长度轴的数组为空。轻量的一维 `Buffer<T>` 和二维 `Matrix<T>` 继续用于紧密布局的内核。
- `ArrayView<T>` 借用存储。可从 `std::span<T>`、形状、有符号步长和起始元素偏移构造，起始偏移相对于底层存储的开头。构造时检查整个访问范围。`at` 校验下标。所有者销毁或重分配后，借用视图失效。
- `slice(axis, start, count, step)` 的第三项是元素数，轴可用负数，起始下标从零计。`transpose()` 反转所有轴，也可以显式给出轴排列。`reshape` 要求行主序连续且元素数不变。`broadcast_to` 沿末尾轴对齐，把重复轴的步长置零并返回只读视图。这些操作仅复制元数据。
- `map_into` 可接收一至三个同精度实数输入，调用已有的 `*_into` 向量内核。二元和三元内核需要接受长度为一的广播输入。`transform_into` 逐元素调用自定义函数，可以混用实数和复数，无需生成中间数组。调用方控制表达式的运算与舍入顺序。并行执行时函数必须允许并发调用。
- 输出形状必须等于广播结果，且每个输出位置对应独立元素。允许完全相同的输入输出视图，也支持可证明分离的交错切片。对不能证明安全的部分重叠抛出 `ShapeError`。布局校验先于写入。用户函数在计算中抛异常时可能已有部分写入。

## 存储与精度

默认的 `radix::memory::resource()` 提供至少 64 字节对齐的分配。可以把自定义 `std::pmr::memory_resource&` 传给 `Array` 或 `memory::Workspace`，资源必须比所有使用者活得久。自定义资源需要满足请求的对齐。工作区只供一个参与线程使用，`get<float>(n)` 或 `get<double>(n)` 返回未清零的暂存空间，再次获取后旧视图失效。`reserve` 只扩容，`release` 归还存储。

非 MinGW 平台每线程只缓存一个超过 64 KiB 且不超过 4 MiB 的空闲块，按字节数精确匹配。加上小块缓冲区，空闲容量上限小于 4 MiB + 132 KiB。可用 `memory::cached_bytes()` 查询、`memory::clear_cache()` 清空当前线程的空闲存储，Python 对应 `core.cached_bytes()` 和 `core.clear_cache()`。MinGW 只缓存全局共享的小块。清理不触及仍由数组或切片持有的存储。

遍历器按输出步长确定内轴，合并可以按相同比例推进的相邻轴。连续区间直接复用一维内核。一般切片按块收集和写回，每个输入和输出各预留至多 4 KiB，三输入情形每个参与线程的浮点暂存区至多 16 KiB。这一上限不包含结果、类型转换、视图元数据和内核本身使用的临时存储。

`promote` 和 Python `result_type` 按 Radix 计算类型提升。仅有半精度或单精度实数时使用 FP32，加入布尔、整数或双精度后使用 FP64。复数按分量精度提升到 complex64 或 complex128。`precision` 提供有效位数、累加类型和是否需要乘积残差，`convert` 在等长且互不重叠的 FP32 与 FP64 连续区间间转换。公开初等函数和实数逐元素内核仍限 FP32、FP64，复数可用于存储和 C++ 自定义表达式。

## Python 使用

```python
import numpy as np
from radix import core, arithmetic as ar

x = np.arange(1024, dtype=np.float64)[:, None]
y = np.arange(1024, dtype=np.float64)[::-1]
shape = core.broadcast_shape(x.shape, y.shape)
dst = core.empty(shape, core.result_type(x.dtype, y.dtype))
with core.execution(threads=4, grain=32768, simd="auto"):
    ar.add(x, y, out=dst[:, ::-1])
assert dst[1, 0] == 1
```

- `empty`、`zeros`、`ones` 和 `full` 支持 FP32、FP64、complex64 与 complex128，返回可写、行主序的对齐数组。必须先写满 `empty` 再读取。`full` 省略类型时采用 Radix 提升规则。
- 重复查询时，`finfo` 与 `constants` 各缓存两种实数格式，`result_type` 与 `broadcast_shape` 各缓存至多 64 个参数组合，缓存仅包含类型或形状元数据。
- 输入自然对齐、字节序和类型匹配时可直接借用切片与转置。浮点类型不匹配时在广播前转换。新建逐元素结果通常为行主序，同形状的列主序输入可以保留列主序。显式 `out=` 允许行主序、列主序、反向和带间隔的可写输出，不进行隐式转换。
- `cpu_info()` 给出逻辑线程、缓存容量和可用的指令集。未知缓存容量记为 0。`kernel_for` 查询连续、互不重叠输入的计划内核。硬件和环境变量限制始终有效。
- `RADIX_NUM_THREADS` 在首次查询进程上限时读取。默认最多 8 个线程，显式配置最高 32。局部 `threads` 可进一步降低上限，0 恢复进程上限，也影响线性代数。逐元素的 `grain` 是估算每个参与线程工作量的元素数，单一连续块串行调用向量内核。嵌套或竞争调用可以串行执行。
- 作用域只影响当前调用线程及其委派的遍历任务，退出或抛异常时恢复。`simd` 可取 `"auto"`、`"avx2"` 或 `"scalar"`，限制逐元素向量分派。标量初等函数和线性代数保留各自的指令策略。C++ 对应 `execution::Context` 与 `execution::ScopedContext`。

见[验证步骤](validation.md)和[跨版本对照](performance-dev15.md)。
