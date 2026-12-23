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

### 运行时分派与硬件加速

[运行时分派](../src/backend/dispatch.cpp) 在第一次使用时检测 CPU 和操作系统对 AVX2 寄存器的支持。在此基础上独立检测 FMA3。编译时仅 [AVX2 内核](../src/backend/avx2.cpp) 和两个 FMA 专用源文件使用扩展指令集。未通过检测时，基础代码可以直接运行。

[标量入口](../include/radix/elementary.hpp) 除开方外都内联读取[函数表指针](../include/radix/detail/elementary_dispatch.hpp)。启用 FMA 构建时，指针初始指向[首次调用入口](../src/elementary/trigonometry.cpp)，检测后指向普通或 [FMA 内核](../src/elementary/fma.cpp)。多线程同时首次进入时会选中同一张表。两张表都以常量初始化，指针只切换目标，不发布动态数据，因此可以使用宽松原子读写。禁用 FMA 构建时直接指向普通表。后续调用只需读取一次指针，再间接调用对应函数。更新到此版后，C++ 调用端与静态库需一起重编译。

数组入口按批选择 [AVX2 + FMA 内核](../src/backend/avx2_fma.cpp) 或普通 AVX2 内核。两条路径共享算法。[融合乘加](../src/backend/fma_ops.hpp) 用一条指令计算乘积的舍入残差 `a*b − p` 或求商、开方时的 `x − a*b`。普通实现用 Dekker 拆分求残差。多项式和部分补偿步骤显式选择融合乘加，编译器不自动合并其他乘加表达式。两种配置的中间舍入可能不同，最后一位允许在精度阈值内变化。三角函数有独立的标量快速路径和舍入检查，测试逐项核对两种入口的结果。

| 功能 | 构建时排除 | 启动前关闭 | Python 检查 |
| --- | --- | --- | --- |
| AVX2 及 FMA3 | `-DRADIX_ENABLE_SIMD=OFF` | `RADIX_DISABLE_SIMD=1` | `radix.core.backend` |
| 仅 FMA3 | `-DRADIX_ENABLE_FMA=OFF` | `RADIX_DISABLE_FMA=1` | `radix.core.fma_enabled` |

导入 Python 模块时已经完成检测。改变环境变量后需启动新进程。FMA3 用于下表的指数、对数、幂、三角和反三角函数，单精度输入也在双精度中间值上执行补偿。

| 批量运算 | 实现 |
| --- | --- |
| `add`、`subtract`、`multiply`、`divide` | 8 个单精度或 4 个双精度元素一组，支持任一侧单元素广播 |
| `abs`、`trunc`、`floor`、`ceil`、`round` | 位掩码、向量舍入和中点修正 |
| `sqrt` | 硬件向量开方。x86-64 单个数与尾部使用标量硬件指令，其他架构使用逐位算法 |
| `exp`、`exp2`、`expm1` | 每组 4 个双精度中间值，查表恢复尾数，按位构造缩放因子。接近上下溢的分组转到标量路径 |
| `log`、`log2`、`log10`、`log1p` | 按位拆分指数、并行查表与多项式求值。`log1p` 同步补偿加法残差 |
| `pow` | 两个输入都可广播。正底数的常用固定指数可直接计算，其他常规输入使用对数与指数分段表 |
| `sin`、`cos`、`tan` | 并行消减 π/2，按象限掩码选择正弦或余弦，正切用低位修正商 |
| `asin`、`acos`、`atan`、`atan2` | 通过半角或加角公式缩小参数。半角计算保留硬件开方的残差，`atan2` 支持广播 |

从借用视图读取时允许首地址未按向量宽度对齐。向量内核只处理完整组，标量循环接管尾部。`fmod` 仍为标量实现。大整数与定点数独立于浮点数组后端。

[初等函数的 AVX2 实现](../src/backend/avx2_math.hpp) 与标量共享对数、指数、幂和反三角多项式。正弦、余弦、正切的数组路径按象限归约，标量路径在常见范围内用更细的角度表。单精度输入也按 4 个双精度中间值一组计算。若一个分组里出现需要额外处理的值，例如需定点归约的角度、负数底数、接近溢出的幂或反三角函数的端点，该组调用标量内核，后续组仍可向量化。Windows x64 的栈仅保证 16 字节对齐。MinGW GCC 构建会检测汇编器是否能为 AVX2 翻译单元生成非对齐读写，避免 32 字节临时值在栈上触发对齐错误。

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

算法假定默认的最近舍入模式，保留次正规数和有符号零。C++ 使用基础算术、位操作与 `frexp`、`ldexp`、`copysign` 等浮点原语。编译时关闭会重新排列补偿表达式的快速数学优化。

### 基础算术

[四则运算](../src/arithmetic/arithmetic.cpp) 使用原生浮点指令。`trunc` 根据指数清除小数位，`floor`、`ceil` 按方向修正，`round` 在半整数处远离零。`fmod` 对规格化的有效数做二进制长除，逐次倍增、消减并恢复符号，避免先求商导致溢出。余数与被除数同号。

### 极小极大逼近与求值

[系数生成脚本](../accuracy/generate_tables.py) 使用 256 位 MPFR。它把影响舍入的低次项单独保留，针对剩余函数做无权绝对误差的 [Remez 交换](../accuracy/remez.py)。对有 N 个系数的多项式，从 N+1 个切比雪夫极值点出发，用差商求解交错误差方程，再在相邻区间寻找新的误差极值。符号不再交错或迭代未收敛会导致生成失败。接近零时的可去奇点用解析极限处理。

| 目标 | 拟合的余项 | 自变量区间 | 余项系数个数 |
| --- | --- | --- | ---: |
| `sin` | (sin(x)/x − 1 + z/6 − z²/120) / z³ | z = x² ∈ [0, (π/4)²] | 6 |
| `cos` | (cos(x) − 1 + z/2 − z²/24) / z³ | z = x² ∈ [0, (π/4)²] | 6 |
| `atan` | (atan(x)/x − 1 + z/3 − z²/5) / z³ | z = x² ∈ [0, (√2−1)²] | 12 |
| `asin` | (asin(x)/x − 1 − z/6 − 3z²/40) / z³ | z = x² ∈ [0, 1/4] | 16 |
| `exp` | (exp(r) − 1 − r − r²/2) / r³ | r ∈ [−ln 2/64, ln 2/64] | 6 |
| `log` | (log(1+r) − r + r²/2) / r³ | r ∈ [−1/128, 1/128] | 8 |

[系数量化](../accuracy/quantize.py) 从高精度 Remez 解逐项舍入到 binary64 的结果出发。在 257 个切比雪夫极值点上，对每个系数单独调整，目标为最小化 |t³·(f(t)−P(t))| 的峰值，t 为表中的 z 或 r。固定其他系数后，误差是改变量的仿射函数。把斜率统一为负，求上包络与取负下包络的交点，比较交点两侧的相邻 binary64 候选值，仅接受峰值下降的改动。最多扫描四轮，得到离散局部改进。另用均匀网格复测。奇函数还需乘回 x。

[生成结果](../src/backend/minimax.hpp) 用十六进制常量保存舍入后的 binary64 系数。初始 Remez 解最小化余项的无权绝对误差，离散搜索采用上面的权重。系数的量化、归约、缩放和浮点求值还会引入误差，因此需要独立验证整个函数的 ULP 距离。

[求值器](../src/backend/polynomial.hpp) 按 Estrin 方法将相邻系数两两分组，让各组与幂次计算独立进行。8、12 和 16 个系数分别分成两组、三组和四组四项式，再用四次幂及八次幂合并。高位乘积一产生就能用于多项式，残差在最后累加。一般的高低位相乘仍保留规格化步骤。

### 平方根、指数和对数

- [开方内核](../src/elementary/sqrt_kernel.hpp) 在 x86-64 上使用 SSE2 基线中的标量开方指令，直接以输入精度舍入，与 AVX2 运行时开关独立。其他架构使用逐位开方。它将有效数归约到 `[1,4)`，再逐位生成 24 或 53 位有效数字，使用整数余数确定最终舍入。原生测试每种精度比较 50,000 个随机位模式中的有限非负数。
- [指数内核](../src/backend/exp_kernel.hpp) 将 `exp` 和 `expm1` 的输入归约为 `(k + j/32)·ln 2 + r`，其中 `0 ≤ j < 32`。`exp2` 先去除二进制步长，再乘以分段的 ln 2。余量的绝对值约在 ln 2/64 内。用 8 次多项式求值。一次项与平方项可独立计算。先求 r 的高位平方及其舍入残差，再分别把一次和二次增量并入查表值。低位累加归约、平方与两次乘加的残差。`expm1` 在缩放前扣除 2⁻ᵏ，避免在零附近相消。[次正规数处理](../src/elementary/scalar_exp.hpp) 直接在最小正次正规数的单位上舍入，中点用尾数低位及奇偶性判定。
- 当 |x| ≤ 2⁻⁷（`exp2` 为 2⁻⁶），标量指数函数的步数为零，可以省去查表与缩放。对于 `exp(2⁻⁵³)` 和 `expm1(2⁻⁵²)`，分别截断到一次项和二次项时恰好处于舍入中点，下一项为正。两个入口都取上方相邻值。
- 最近舍入模式下，将步数加上 `0x1.8p52` 即可把它舍入到整数，再减去该常数得到 n。AVX2 路径直接用编码的低 5 位索引两张表，清除低 5 位并左移 47 位得到二进制指数增量。直接加到结果的指数位完成缩放，从 1.0 的位模式减去增量得到 2⁻ᵏ。只在结果可安全缩放时使用，越界时整组调用标量内核。
- [对数内核](../src/backend/log_kernel.hpp) 把正数写成 2ᵏm，1 ≤ m < 2。尾数的前 8 个小数位直接给出表索引 i。通常每两个相邻分段共享一个中心，最后两格使用 2 作为中心。表内 j 是 256 除以中心后最接近的整数。归约余量 r = mj/256−1 落在 2⁻⁶⁰ 的网格上，绝对值至多 3/512，可以用一次 FMA 精确计算，也可以分拆尾数后精确求和。
- 对数表把 j 和 −ln(j/256) 的高位放在同一个浮点数里。通过按位掩码取出 j，再相减取出高位。AVX2 每组只需两次 gather，第二次读取对数低位。对数高位是 2⁻³⁶ 的整数倍，和 k·ln 2 的高位能精确相加。标量在 |x−1| < 2⁻⁸ 时直接使用 x−1。`log2` 和 `log10` 用拆分常数换底，有 FMA 时在最后一次乘加中完成舍入。
- `log1p` 在 |x| ≤ 2⁻⁸ 时直接计算多项式，其余输入保留 1+x 的加法残差。混合两类输入的向量通过掩码选用结果，直接计算时将其余元素清零，避免把极大数送入多项式。
- [幂函数](../src/elementary/scalar_log.hpp) 对正底数计算 exp(y·log(x))。乘积保留高低位，按 ln 2/32 归约后复用补偿指数内核。乘积绝对值不超过 2⁻⁷ 时，标量可跳过指数表。标量和 AVX2 对一般幂都补偿对数三次项，减少 y 放大低位误差的风险。接近最小次正规数的一半时，舍入前的乘积决定是否返回零。有限负底数需要整数指数，用奇偶性确定符号。
- [查找表](../src/backend/log_tables.hpp) 在构建前已经生成。修改分段时可用 `python accuracy/generate_tables.py` 重新生成，采用 256 位 MPFR。C++ 内核运行时无需 MPFR。

### 三角和反三角

[标量三角函数](../src/elementary/scalar_trig.hpp) 在 2⁻⁷ < |x| < 4096 时先选取最接近的 π/512 倍数。以 n/256 复用三段 π/2 消减，主余量约在 ±0.003068 弧度内。[半周表](../src/backend/circular_table.hpp) 保存 512 对正余弦的高低位，共 16 KiB。用角度加法公式分别补偿线性项、七次正弦和八次余弦的余项。正切复用两组余项和同一个表项。余量绝对值小于 2⁻²⁷ 或无法判定舍入时，重新从原始参数归约。

较大输入、回退和数组内核使用的[角度归约](../src/elementary/reduction.cpp) 将绝对值分解为 `n·π/2 + r`，保留象限和位于 `[-π/4, π/4]` 的余量。[常见路径](../src/elementary/reduction.hpp) 利用同样的整数舍入技巧取得象限，用三段 π/2 消减。前两段分别有 31 和 32 个有效位，乘以不超过 20 位的整数 n 时仍然精确。输入达到 2²⁰，或在非零的 π/2 倍数附近消减后的余量小于 2⁻²⁷ 时，改用 1280 位 2/π 定点表和整数乘法。先在定点域计算到最近整数的距离，再转换为浮点，避免极小余量在相减时消失。

[三角内核](../src/backend/trig_kernel.hpp) 保留归约余量的高低两部分。正弦和余弦在小区间内用多项式近似，并补偿低次项的舍入误差。该路径的标量正弦和余弦按象限只计算一个多项式，用符号位合并象限与输入符号。正切利用两个多项式结果的低位修正商，减少极点附近的误差。正切与反正切的归约除法先求分母倒数，初始商和余量修正复用同一倒数。

对于 2⁻²⁷ ≤ |x| ≤ 2⁻⁷ 的标量输入，`sin`、`cos`、`tan` 和 `atan` 先求四项短级数修正量，再用 FastTwoSum 保留它加到主项时的残差。主项为 x 或 1。按较小的相邻浮点间距计算，距舍入中点不足 1/512 个间距时重新走完整内核。这个保护范围只用于小角度区间。

[反三角函数](../src/elementary/scalar_trig.hpp) 将 `atan` 和 `atan2` 的自变量归约到绝对值不超过 tan(π/8) 的范围，把 π/4 归约与象限修正合并为一次偏移，同时保留低位。`asin` 和 `acos` 在 |x| ≤ 1/2 时直接使用反正弦级数。其他有限定义域内的输入使用半角公式，求 √((1−|x|)/2) 并用平方残差修正。x86-64 上半角公式使用硬件标量或向量开方。`atan` 与 `asin` 小区间多项式保留三次和五次项的低位。七次及更高项使用上表的余项多项式。

### 靠近舍入中点时的二次计算

标量角度表路径用固定阈值。正弦与余弦预留较小相邻间距的 1/2048，正切预留 1/1024。依据见[舍入误差界](rounding-bounds.md)。没有通过检查时，直接对重新归约的参数做二次求值。

其他三角和反三角常规内核得到高低两部分 h、l。用 |h| 的前一个浮点数所在区间确定较小的间距，2 的整数次幂也适用。比较 |l| 与半个间距，给归约和求值误差留出余量。余量有固定下限，并随归约变量的六次方增长，因为相对主项的未补偿余项从这一阶开始。FMA 和普通乘加采用不同余量，常数见[舍入检查](../src/backend/trig_kernel.hpp)。角度的符号在检查后恢复。

当检查无法判别时，[二次求值](../src/elementary/refine.hpp) 保留归约输入的高低位，以双字 Horner 法分别计算奇偶次项，再合并结果。两条求值链使用与常规路径相同的 FMA 或 Dekker 乘积补偿。[较长的系数表](../src/backend/refinement.hpp) 由 256 位 MPFR 生成，系数拆成两个 binary64。正切重算分子与分母，反三角函数重做最终的象限或半角变换。AVX2 每组四个元素，有一个接近中点就转入标量路径，仅对需要的元素做二次计算。运行时不链接 MPFR。

这一设计参考 [CORE-MATH 的舍入判别和精算过程](https://members.loria.fr/PZimmermann/papers/coremath.pdf#page=4)。标量短级数和角度表通过判定的路径有解析保证。大角度、AVX2 三角函数和其他反三角路径的保护范围仍来自误差估计与抽样。二次求值也有精度上限。独立的 [MPFR 区间验证](validation.md) 只对实际检验的输入确定目标值。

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
