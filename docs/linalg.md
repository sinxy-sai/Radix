# 线性代数 · 0.5.0.dev3

本模块提供实数向量归约、矩阵向量乘法和矩阵乘法。C++ 使用 [`<radix/linalg.hpp>`](../include/radix/linalg.hpp)，链接 `radix::linalg` 或 `radix::radix`。Python 使用 [`from radix import linalg`](../python/radix/linalg.py)。

| 调用 | 输入形状 | 输出 | 计算 |
| --- | --- | --- | --- |
| `sum(x)` | `(k,)` | 标量 | 所有元素之和 |
| `dot(a, b)` | `(k,)`、`(k,)` | 标量 | 对应元素的乘积之和 |
| `norm(x)` | `(k,)` | 标量 | 欧几里得范数，即平方和的平方根 |
| `matvec(a, x)` | `(m,k)`、`(k,)` | `(m,)` | 每行与向量的点积 |
| `matmul(a, b)` | `(m,k)`、`(k,n)` | `(m,n)` | 左矩阵的行与右矩阵的列做点积 |

## 类型和边界

- C++ 对同一种 `float` 或 `double` 实例化。输入为 `VectorView<T>` 和 `MatrixView<T>`。矩阵的行内元素连续，行与行之间可留填充。返回值分别为 `T`、`Buffer<T>` 或 `Matrix<T>`。
- Python 接受列表和 NumPy 实数数组。所有输入均为 `float16` 或 `float32` 时，目标精度为 `float32`，其余为 `float64`。归约在目标精度舍入后转成 Python `float`。数组结果由独立的原生存储持有，支持切片。需要时会复制非连续、未对齐或字节序不同的输入。
- 向量要求一维，矩阵要求二维。内维必须匹配，长度 1 也按此规则处理。维度或形状错误抛出 `ShapeError`。当前范围不含复数、批量矩阵广播、按轴归约及矩阵分解。
- 空向量归约为正零。乘积内维为零时，结果保持外维形状，元素全为零。精确相消也返回正零，负的非零精确结果下溢时保留负号。
- 含 NaN、零乘无穷或正负无穷相加的点积返回 NaN。二范数遇到无穷返回正无穷，其余含 NaN 的输入返回 NaN。

## 示例

```python
import numpy as np
from radix import linalg as la

a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
x = np.array([1, 0, -1], dtype=np.float32)
assert la.dot(x, x) == 2
assert la.norm([3, 4]) == 5
assert la.sum([1e16, 1, -1e16]) == 1
assert la.matvec(a, x).tolist() == [-2, -2]
assert la.matmul(a, a.T).tolist() == [[14, 32], [32, 77]]
```

```cpp
#include <radix/linalg.hpp>

int main() {
    const double raw[] = {1, 2, 0, 3, 4};
    const double x[] = {3, 4};
    const radix::MatrixView<double> a(raw, 2, 2, 3);
    const auto y = radix::linalg::matvec<double>(a, x);
    return y[0] == 11 && y[1] == 25 ? 0 : 1;
}
```

## 计算后端

[向量归约](../src/linalg/vector.cpp)和[矩阵乘法](../src/linalg/matrix.cpp)依据 Core 检测到的 CPU 能力选择实现。Python 调用 `radix.linalg.gemm_backend()`，C++ 调用 `radix::linalg::gemm_backend()`，可查询矩阵乘法能用的最高级内核，返回 `avx512`、`avx2_fma` 或 `scalar`。具体调用还会根据形状和数值选择路径。通用数组后端 `radix.core.backend` 仍报告 `avx2` 或 `scalar`。

- 长度达到 4 且支持 AVX2 和 FMA3 时，[向量内核](../src/linalg/kernels/avx2_fma.cpp)用双精度向量寄存器并行计算，尾部按四项和剩余标量处理。单精度求和及点积每 1,024 项合并一次。双精度点积用 FMA 恢复乘积残差。小于 65,536 项时跳过并行分段的临时存储。
- 二范数的单精度输入直接用双精度平方。双精度输入按块检查绝对值最大值，位于 [2⁻⁴⁰⁰, 2⁴⁰⁰] 时直接平方，其他非零有限块先按二进制指数缩放。各块按固定顺序对齐指数、合并补偿项，最后开方并还原尺度。遇到非有限数，标量实现处理无穷和 NaN 的优先级。
- 矩阵向量乘法每组分配 8 行。矩阵乘法的 m、k、n 均不小于 4 且启用 AVX2 和 FMA3 时，优先进入 [GEMM 内核](../src/linalg/kernels/gemm.cpp)。m ≤ 8、k ≤ 16、n ≤ 16 时只需一块栈上临时空间。
- 其余适用的乘积将左矩阵按行、右矩阵按 16 列一组转换为双精度并打包。每次调用只打包一次，完成后供不同输出块只读共享。对每个不超过 32×64 的输出块，沿内维以 256 项为一段更新局部结果。行数或列数不超过 64 时，相应方向的块宽减至 16。部分行列只在临时空间内补零。
- [寄存器微内核](../src/linalg/kernels/registers.hpp)对每个内维位置广播左侧元素，复用右侧两个向量。AVX-512 下单精度每次更新 8×16 个结果，双精度更新 4×16 个结果。AVX2 下分别为 4×8 和 2×8。每个任务独自完成一个输出块的全部内维累加。
- 一次调用的打包数据上限为 64 MiB，另有每组的峰值记录。全进程最多复用一份 8 MiB 的打包缓冲区。每次都会重新读取输入，其他调用可使用独立存储，无需等待缓存。内维超过 8,192、超过空间上限、分配失败或输入不满足数值范围时，使用原有的 16×16 流式分块或标量实现。
- 进程启动前可设置 `RADIX_DISABLE_AVX512=1`，构建时可设置 `-DRADIX_ENABLE_AVX512=OFF`。关闭 SIMD 或 FMA 也会禁用宽寄存器内核。详见[后端说明](architecture.md)。

## 精度与重算

[标量累加器](../src/linalg/reduction.hpp)使用双精度 TwoSum，保留主和、低位及低位舍入损失。单精度乘积能以双精度精确表示，双精度乘法使用融合乘加恢复乘积残差。

向量内核为每组输出提供误差上界。令 u = 2⁻⁵³，默认就近舍入并保留次正规数。

- 单精度向量和流式矩阵乘积同时计算双精度的和与绝对值之和。对于长度为 k 的累加链，k < 2⁵⁰ 时用 4ku 乘已计算的绝对值之和作为保守误差界。向量横向合并的层数也计入 k。
- 双精度向量和流式矩阵内核用 TwoSum 更新主和，记录补偿项绝对值的峰值。把一次更新前后的补偿项相减，可以将该次并入的舍入残差限制在峰值的三倍以内。每次更新按峰值的 8u 计入误差预算。过小乘积可能丢失低位，向量按段、矩阵按块回到标量检查。
- 最终检查估计误差能否越过目标精度的舍入中点。区间过宽时，先按标量顺序重新补偿累加。仍有歧义、出现中间溢出或极小乘积时，才使用 `BigInt` 以最小次正规数的平方为单位精确累加，按[目标精度直接舍入](../src/arithmetic/dyadic.hpp)。
- 二范数使用补偿平方和的近似值开方，单独以 1 ULP 作为样本验收阈值。求和和各类内积的样本阈值为 0 ULP。

### 寄存器微内核的舍入判断

设 k 为内维，P 为两个输入绝对值最大值的乘积。先检查输入是否有限。全零矩阵与有限矩阵相乘得到正零。常规打包路径要求两侧的非零峰值均位于 [2⁻⁴⁵⁰, 2⁴⁵⁰]。

- 单精度使用双精度 FMA 累加。第 j 步舍入前的和不超过 jP(1+u)ʲ。对各步误差求和并为区间端点的加减预留余量，取半径 Pk(0.51k + 1.6)u。仅当上下端点转换为单精度后的位模式相同，才接受该值。
- 双精度取 B = 2^(⌊log₂(kP)⌋ + 3)，主和从 1.5B 开始。即使所有项同号，主和仍位于 [B, 2B)，所以相邻主和之差和最后去掉偏移量的减法均精确。令新主和为 FMA(a, b, h)，再以 FMA(a, b, h − 新主和) 恢复本步残差。每步残差绝对值不超过 uB，残差计算和低位累加的误差以 8k²u²B 为界。最后用 TwoSum 合并，检查低位绝对值加误差上界是否小于较窄一侧间距的一半。
- 两条路径都只重算无法判定的输出元素。相消、极小结果和舍入中点仍由标量补偿及必要时的整数累加处理。若输入跨越很宽的指数范围，统一误差界可能触发较多重算。

## 线程设置

[调度器](../src/linalg/parallel.cpp)默认使用至多 8 个参与线程，包含调用者。可在进程首次使用调度器之前设置 `RADIX_NUM_THREADS`。正整数上限为 32，零和无效值使用默认设置。C++ 用 `radix::linalg::thread_limit()` 查询，Python 用 `radix.linalg.thread_limit()` 查询。返回值表示上限，实际参与线程数取决于任务量和可用工作线程。

```powershell
$env:RADIX_NUM_THREADS = "1"
python -c "from radix import linalg; print(linalg.thread_limit())"
```

长度达到 65,536 的归约才会划分多个任务，每段至少 32,768 项，最多 64 段。矩阵打包按输入元素数、计算按输出块数和乘积数分别限制并行度。64 阶及更小的常规方阵乘法在调用线程内完成。归约分段与合并顺序固定。Windows 使用系统线程池，其他平台采用 C++20 `std::jthread`。若已有一个调用占用并行调度器，其他调用仍能在各自的调用线程执行，避免嵌套创建线程组。Python 计算期间释放 GIL。额外 BLAS 库只用于基准测试。

## 验证与计时

```sh
python -m accuracy.verify focus --group linalg
python -m accuracy.linalg --backend --samples 1024 --seed 2026 --json build/reports/linalg.json
```

[参考检查](../accuracy/linalg.py)使用 4,608 位 MPFR，覆盖宽指数、相消、跨线程舍入中点、面板边界和非整块输出。第二条命令共检查 14,882 个输出。本机 MSVC Release 下，求和和各类点积最大误差为 0 ULP，二范数单精度为 0 ULP，双精度为 1 ULP。这些结果仅适用于已测样本。

[dev3 与 dev2、NumPy、OpenBLAS 和 oneMKL 的对比](gemm-performance.md)记录了基准配置和结果。[日常基准](../benchmarks/run.py)保留 4,096 元素向量和 64 阶方阵，便于快速复核。
