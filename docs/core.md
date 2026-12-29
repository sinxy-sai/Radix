# Radix Core

Core 提供数组存储、视图、遍历、数值类型和执行策略。C++ 通过 `#include <radix/core.hpp>` 和 CMake 目标 `radix::core` 使用，Python 通过 `from radix import core` 使用。调用算术或初等函数时还要链接相应模块。

## 代码放在哪里

| 功能 | 公共接口与模板 | 编译实现 |
| --- | --- | --- |
| 存储 | [allocator](../include/radix/core/allocator.hpp)、[memory](../include/radix/core/memory.hpp)、[buffer](../include/radix/core/buffer.hpp)、[workspace](../include/radix/core/workspace.hpp) | [memory](../src/core/memory) 包含对齐分配、缓存、工作区和内部所有权转移 |
| 数组 | [array](../include/radix/core/array.hpp)、[view](../include/radix/core/view.hpp)、[matrix](../include/radix/core/matrix.hpp) | [array](../src/core/array) 校验形状、步长、偏移和重叠 |
| 遍历 | [shape](../include/radix/core/shape.hpp)、[strides](../include/radix/core/strides.hpp)、[broadcast](../include/radix/core/broadcast.hpp)、[iterator](../include/radix/core/iterator.hpp) | [iterator.cpp](../src/core/array/iterator.cpp) 合并相邻轴、划分任务和整理分块 |
| 表达式与归约 | [expression](../include/radix/core/expression.hpp)、[reduction](../include/radix/core/reduction.hpp)、[tensor](../include/radix/tensor.hpp) | [reduction.cpp](../src/core/array/reduction.cpp) 规划分组，[tensor](../src/tensor) 执行分块、补偿和复数内核 |
| GPU | [gpu.hpp](../include/radix/gpu.hpp) | [Backend](backends.md) 管理设备、显存和内核编译 |
| 执行 | [execution](../include/radix/core/execution.hpp)、[backend](../include/radix/core/backend.hpp) | [execution](../src/core/execution) 管理线程预算与任务，[backend](../src/core/backend) 检测 CPU 并分派内核 |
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

- `Array<T>` 持有行主序数据，按形状构造时值初始化，复制后数据独立。零维 `{}` 有一个元素，有零长度轴的数组为空。移动构造不分配新的数据或形状存储，移出后的形状为 `{0}`。跨内存资源移动赋值会沿用目标的分配器。轻量的一维 `Buffer<T>` 和二维 `Matrix<T>` 继续用于紧密布局的内核。
- `ArrayView<T>` 借用存储。可从 `std::span<T>`、形状、有符号步长和起始元素偏移构造，起始偏移相对于底层存储的开头。构造时检查整个访问范围。`at` 校验下标。所有者销毁或重分配后，借用视图失效。
- `slice(axis, start, count, step)` 的第三项是元素数，轴可用负数，起始下标从零计。`transpose()` 反转所有轴，也可以显式给出轴排列。`reshape` 要求行主序连续且元素数不变。`broadcast_to` 沿末尾轴对齐，把重复轴的步长置零并返回只读视图。这些操作仅复制元数据。
- `map_into` 可接收一至三个同精度实数输入，调用已有的 `*_into` 向量内核。二元和三元内核需要接受长度为一的广播输入。`transform_into` 逐元素调用自定义函数，可以混用实数和复数，无需生成中间数组。调用方控制表达式的运算与舍入顺序。并行执行时函数必须允许并发调用。
- 输出形状必须等于广播结果，且每个输出位置对应独立元素。允许完全相同的输入输出视图，也支持可证明分离的交错切片。对不能证明安全的部分重叠抛出 `ShapeError`。布局校验先于写入。用户函数在计算中抛异常时可能已有部分写入。

## 存储与精度

默认的 `radix::memory::resource()` 提供至少 64 字节对齐的分配。可以把自定义 `std::pmr::memory_resource&` 传给 `Array` 或 `memory::Workspace`，资源必须比所有使用者活得久。自定义资源需要满足请求的对齐。工作区只供一个参与线程使用，`get<float>(n)` 或 `get<double>(n)` 返回未清零的暂存空间，再次获取后旧视图失效。`reserve` 只扩容，`release` 归还存储。

非 MinGW 平台每线程至多缓存一块超过 64 KiB 的空闲存储，按字节数精确匹配。4 MiB 以内可直接缓存。超过 4 MiB 到 16 MiB 的块需要在同一线程重复归还相同大小的存储，且所有线程缓存的这部分合计不超过 32 MiB。更大的块直接归还分配器。每线程小块另占不到 132 KiB。`memory::cached_bytes()` 查询当前线程的空闲字节数，`memory::clear_cache()` 释放这些存储并清除尺寸记录。Python 对应 `core.cached_bytes()` 和 `core.clear_cache()`。MinGW 只缓存全局共享的小块。清理不触及仍由数组或切片持有的存储。

遍历器按输出步长确定内轴，合并可以按相同比例推进的相邻轴。连续区间直接复用一维内核。一般切片按块收集和写回，按输入、输出的总字节宽度分配约一半 L1 数据缓存的空间。一般视图计入收集和写回，每个元素按至少 16 字节估算。全部非标量输入方向一致且反向连续时，可以正向读取它们，只反转一次输出。单块元素数向下取整为 2 的幂，限制在 16 到 8192 之间。该预算不包含结果、类型转换、视图元数据和内核本身使用的临时存储。

`promote` 和 Python `result_type` 按 Radix 计算类型提升。仅有半精度或单精度实数时使用 FP32，加入布尔、整数或双精度后使用 FP64。复数按分量精度提升到 complex64 或 complex128。`precision` 提供有效位数、累加类型和是否需要乘积残差，`convert` 在等长且互不重叠的 FP32 与 FP64 连续区间间转换。实数逐元素内核使用 FP32 和 FP64，复数接口使用 complex64 和 complex128。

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

- `empty`、`zeros`、`ones` 和 `full` 支持 bool、int32、FP32、FP64、complex64 与 complex128，返回可写、行主序的对齐数组。必须先写满 `empty` 再读取。`full` 省略类型时保留布尔掩码，数值输入采用 Radix 提升规则。
- 重复查询时，`finfo` 与 `constants` 各缓存两种实数格式，`result_type` 与 `broadcast_shape` 各缓存至多 64 个参数组合，缓存仅包含类型或形状元数据。
- 输入自然对齐、字节序和类型匹配时可直接借用切片与转置。浮点类型不匹配时在广播前转换。新建逐元素结果通常为行主序，同形状的列主序输入可以保留列主序。显式 `out=` 允许行主序、列主序、反向和带间隔的可写输出，不进行隐式转换。
- `cpu_info()` 给出逻辑线程、缓存容量和可用的指令集。未知缓存容量记为 0。`kernel_for` 查询连续、互不重叠输入的计划内核。硬件和环境变量限制始终有效。
- `RADIX_NUM_THREADS` 在进程首次查询线程上限时读取。默认最多 8 个线程，显式配置最高 32，均包含调用线程。局部 `threads` 可降低上限，0 恢复进程上限，也影响线性代数。
- `grain` 表示逐元素遍历中每个参与线程的目标工作量。连续的实数数组、比较、掩码和成对输出经过[统一分块](../src/core/execution/blocks.hpp)。不足 2,048 个元素时直接调用内核。大数组按缓存容量、读写量和操作类型选择并行度，非末块按 512 个元素对齐。每个块独立保留广播输入与原位输出之间的关系。
- [执行器](../src/core/execution/thread_pool.cpp)按需创建工作线程。每批任务继承调用者的执行设置，工作线程还会在执行前载入调用者的浮点环境。连续调用可以复用线程，空闲时线程会休眠。嵌套或竞争调用可在自己的线程上完成。
- 作用域只影响当前调用线程及其委派的遍历任务，退出或抛异常时恢复。`simd` 可取 `"auto"`、`"avx2"` 或 `"scalar"`，限制逐元素向量分派。标量初等函数和线性代数保留各自的指令策略。C++ 对应 `execution::Context` 与 `execution::ScopedContext`。

## 类型与累加规则

`dtype_of<T>`、`promote_t<A,B>` 和运行时 `computation_type` 共用同一套 C++ 规则。C++ 的 `Array` 与 `ArrayView` 还可直接存储至多 64 位的有符号或无符号整数。布尔和半精度可作为 Python 输入，计算前转换。下表中的精度是每个实数分量的有效位数。

| 输入组合 | 运算结果 | 补偿求和、内积的累加格式 | 有效位 |
| --- | --- | --- | ---: |
| 仅 FP16、FP32 | FP32 | FP64 | 24 |
| 实数含布尔、整数或 FP64 | FP64 | FP64 加补偿 | 53 |
| complex64 与 FP16、FP32、complex64 | complex64 | 两个 FP64 | 24 |
| 其他含复数的组合 | complex128 | 两个带补偿的 FP64 | 53 |

`core.precision(dtype)` 返回计算类型、累加类型、有效位和是否需要乘积残差。两个有限 FP32 数的乘积可精确存入 FP64，双精度乘积则需跟踪残差。对于布尔和整数，`result_type` 返回浮点计算类型。绝对值超过 2⁵³ 的整数转 FP64 可能舍入。需要精确整数运算时可使用 `arithmetic.BigInt`。

`core.can_cast(src,dst)` 判断目标类型能否无损表示源类型的全部有限值。`core.astype(x, dtype)` 默认要求安全转换，因此拒绝 int64 到 float64。调用者可显式指定 `casting="same_kind"` 或 `"unsafe"`。相同类型配合 `copy=False` 可返回原对象。其他格式转换复用 NumPy，连续、原生字节序的 FP32 与 FP64 互转复用 C++ 内核。

CPU 和 GPU 的执行计划可在寄存器中存放 `bool`、`int32`、`float32`、`float64`、`complex64` 和 `complex128`。设备实际支持的类型由后端决定。其他数值类型可以作为主机输入。CPU 表达式中的 `x.astype(np.float16, casting="unsafe")` 会在执行时先按半精度舍入，再把结果提升到下游运算需要的精度。计划的 `inputs` 里这类主机转换占用一个输入位置，重新绑定时应传转换后的同形同类型数组。GPU 计划拒绝需要在中途转回主机的转换。

## 复数的边界值

`radix.complex` 与 C++ 的 `radix::arithmetic`、`radix::elementary` 使用同一套分量约定。取模与相角分别对应 `hypot(x, y)` 和 `atan2(y, x)`。实轴两侧用虚部的正零与负零区分。例如 `log(-1+0i)` 的虚部为 π，`log(-1-0i)` 的虚部为 −π。Python 中可用 `complex(-1., -0.)` 保留负零。

若复数指数为零，幂返回 `1+0i`，包括底数为零的情况。对零底数与有限非零指数，约定如下。

| 指数 | 实部结果 | 虚部结果 |
| --- | --- | --- |
| 实部为正 | +0 | +0 |
| 实部为负 | +∞ | NaN |
| 纯虚数 | NaN | NaN |

整数幂使结果恰好落在坐标轴上时，库会单独确定零分量的符号。零次幂和部分落轴结果的零符号可能与 MPC 不同。乘除法遇到无穷大时，先提取含无穷大向量的方向，保留另一分量仍可确定的零或无穷大。

## 表达式与归约

```python
import numpy as np
from radix import tensor, complex as cx

@tensor.fuse
def polynomial(x, y, z):
    return (x - y) * (x + y) + z

x = np.arange(24, dtype="f4").reshape(2, 3, 4)
y = np.arange(4, dtype="f4")
z = np.ones_like(x)
a = polynomial(x, y, z)
b = (tensor.lazy(x) * y + z).eval()
s = tensor.sum(b[:, :, ::-1], axis=(0, -1), keepdims=True)
assert s.shape == (1, 3, 1)
d = cx.vdot(x + 1j, x + 1j)
```

- `tensor.lazy` 借用输入，`eval()` 或 `tensor.evaluate` 执行表达式。`@tensor.fuse` 在调用时记录运算并立即求值。修改源数组会影响后续求值。包含延迟表达式的归约、点积、矩阵向量乘法和矩阵乘法可以继续参与建图。用 [`tensor.plan`](dev22.md) 编译后可多次调用，或绑定新的同形状同类型输入。每次绑定重新计算[物理存储形状和结果位置](dev23.md)，保留程序中的逻辑形状。CPU 计划可以缓存原生 NumPy 输入的视图。调用时重新核对形状、类型、步长、地址和对齐状态。形状、类型或步长变化时需要重新绑定。
- C++ 的 `Array` 和 `ArrayView` 可直接组合四则表达式。示例为 `auto expr = a * b + c;` 和 `expr.eval_into(out.view());`。视图元数据和标量按值保存，底层数组需存活到求值结束。直接传入临时拥有型数组会在编译期报错。
- 反复执行相同布局的 CPU 程序时，构造 [`tensor::HostPlan`](../include/radix/tensor/host.hpp)，传入共享的 `tensor::Executable` 和 `tensor::HostView` 序列。它复制布局，借用元素存储，复用[指令配对和临时寄存器分配](../src/tensor/host/compile.cpp)。每次 `run()` 返回独立的结果，使用当前线程的执行配置。对单个结果可调用 `run_into(dst.span())`，目标元素类型、总数必须匹配，数据按行主序写入。C++ 的 `HostPlan::run_into` 遇到部分重叠时先完整计算再写回。Python 的 `tensor.plan` 和 `tensor.evaluate` 对单个主机输出沿用数组接口的规则，允许相同视图，部分重叠会在绑定时抛出 `ShapeError`。源数组必须在使用期间保持地址和布局有效。只读访问可并发，共享可写数据时由调用方同步。参见[安装后示例](../tests/consumer/tensor.cpp)。
- Python 支持四则、幂、整除、取余、比较、布尔逻辑、条件选择和对应的 NumPy ufunc。操作名称、参数数量、数域和结果规则来自 [C++ 操作表](../include/radix/core/program.hpp)。C++ 可调用 `tensor::apply<Operation::where>` 等带类型的数组接口。同一节点被多次引用时每块只计算一次。[分块计划](dev22.md)按后端缓冲区预算和每块 256 条指令的上限自动拆图。乘后加先统一三参精度，保留两次舍入。`fma` 只舍入一次。改变类型前先完成低精度子图。布尔掩码与整数指数单独存储，详见[类型与运算约定](dev19.md)和[带类型的表达式](dev20.md)。同一形状的 CPU 逐元素块使用分块寄存区。跨块结果按自身逻辑形状分配。
- `sum/mean/prod/min/max/norm` 以及布尔归约 `all/any` 接受单轴、负轴、轴元组和 `None`。空元组保留所有维度，每个归约组只有一个元素。`keepdims=True` 保留被归约的轴并置其长度为 1。重复或越界轴报错。`out` 需要与结果的形状和类型一致，当输出与尚未读完的输入重叠时，GPU 图执行器会暂存结果。
- 求和、均值、范数在 CPU 上使用带误差界的累加。接近舍入中点时，用[精确累加器](../src/core/numeric/exact.cpp)重算，包括和会溢出但均值仍有限的情况。多轴归约可跳过重复读取的零步长轴，求和和范数在最终舍入前计入重复次数。乘积按输入顺序计算。空组的和与范数为 0，积为 1，均值为 NaN，极值报错。复数支持和、均值、积与实值范数。空掩码组的 `all` 为真，`any` 为假。
- 链接 `radix::tensor` 可用 `radix::reduce(x.view(), radix::Reduction::sum, radix::Axes{0,-1}, true)`。仅链接 `radix::core` 时也能用 `ReductionPlan` 和 `fold_into` 实现自定义归约。输出按行主序连续存储，折叠保留每组元素的逻辑顺序，组间可并行。
- `radix.complex` 支持四则、实部和虚部提取、共轭、模、相角、幂、指数、对数、三角和双曲函数及其反函数。CPU 乘除在确定结果前保留两个乘积的残差。平方根、对数、幂和反函数分别处理分支切线附近的舍入，部分非有限输入沿用标准库约定。`dot` 不取共轭，`vdot` 先展平输入并对第一个参数取共轭。`matvec`、`vecmat` 和二维 `matmul` 分别对实部、虚部做补偿。

## 调度和 GPU

`core.schedule(elements, tasks=..., bytes_per_element=..., work=...)` 查询当前作用域的 CPU 线程数、每线程工作量阈值和分块大小。默认按 L2 容量和每元素流量估计 `streaming`、`arithmetic`、`reduction` 三种工作量的并行门槛。检测到物理核数时限制默认并行度，较小的流式任务还参考 L3 容量。Windows 上同时查询 NUMA 节点和共享 L3 的缓存组数量。无法检测时退回到保守的缓存预算。显式设置 `threads` 和 `grain` 可覆盖自动策略，仍受进程上限约束。

`gpu.devices()` 枚举可用驱动入口。可通过 `device="cuda:0"`、`"hip:0"`、`"opencl:0"`、`"metal:0"` 选择各后端的第一块卡，或用 `"gpu:0"` 选择全局索引。无设备返回空元组。[后端说明](backends.md)列出了依赖、构建开关和完整运算范围。

```python
from radix import core, gpu
import numpy as np

x = np.linspace(0, 1, 1048576, dtype="f4").reshape(1024, 1024)
for device in gpu.devices():
    with core.execution(device=device):
        a = gpu.asarray(x)
        b = (a * a + a).eval()      # 结果留在设备上
        host = b.numpy()            # 同步并下载
        if device.fp64:
            rows = b.sum(axis=1)    # 主机结果
```

- 默认使用 CPU。主机输入默认返回主机数组，含驻留输入的表达式和矩阵乘法默认保留在原设备。归约和向量点积默认返回主机结果，归约可传入同设备 `out=`。`gpu.synchronize(index)` 等待设备队列。
- [Tensor](../python/radix/tensor.py) 提供 `lazy`、`evaluate`、`fuse`、归约和矩阵乘积。`@` 支持向量和矩阵的四种组合。同一设备的驻留数组可以无损提升，跨设备与有损转换需要调用者显式处理。
- GPU 初等函数采用各设备的数学实现。CPU 的逐位精度验证范围、设备补偿策略与已知限制见[执行后端](backends.md)和[验证步骤](validation.md)。
