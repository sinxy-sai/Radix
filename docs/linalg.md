# 线性代数 · 0.5.0.dev1

首版提供实数向量归约、矩阵向量乘法和矩阵乘法。C++ 使用 [`<radix/linalg.hpp>`](../include/radix/linalg.hpp)，链接 `radix::linalg` 或 `radix::radix`。Python 使用 [`from radix import linalg`](../python/radix/linalg.py)。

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

## 数值方法

[累加器](../src/linalg/reduction.hpp)使用双精度 TwoSum，同时保留主和与补偿项。单精度输入的乘积可在双精度精确表示，双精度乘法通过 `std::fma` 恢复舍入残差。累加器跟踪补偿项丢失的低位，在相邻浮点数间距足以确定舍入时直接返回。

当区间接触舍入中点、中间结果溢出、乘积的低位可能低于双精度次正规范围，或出现非有限数时，按需重算该输出。有限项以最小次正规数的平方为单位转为整数，使用 `BigInt` 累加，最后按[目标精度直接舍入](../src/arithmetic/dyadic.hpp)。假定默认的就近舍入、保留次正规数，编译时禁用浮点重排。

[二范数](../src/linalg/vector.cpp)先以最大元素的二进制指数缩放，避免先平方时溢出或全部下溢。补偿平方和、开方和恢复尺度使用双精度。平方和在开方前已舍入，二范数单独以 1 ULP 为测试阈值。

[矩阵乘法](../src/linalg/matrix.cpp)每次计算连续的至多 32 列，按行读取右矩阵。每个输出的累加顺序与单独计算 `dot` 一致。当前采用单线程标量实现，尚未针对大型矩阵开发 SIMD 或并行内核。

## 验证与计时

```sh
python -m accuracy.verify focus --group linalg
python -m accuracy.linalg --samples 1024 --seed 2026 --json build/reports/linalg.json
```

[参考检查](../accuracy/linalg.py)使用 4,608 位 MPFR，覆盖宽指数输入、相消和 31、32、33 列等分块边界。第二条命令共检查 7,428 个输出。本机 MSVC Release 下，求和和各类点积最大误差为 0 ULP，二范数单精度为 0 ULP，双精度为 1 ULP。该结果仅适用于已测样本。

[基准工具](../benchmarks/run.py)包含相同尺寸的 Python 与 C++ 用例。三个归约各使用 4,096 个元素，`matvec` 和 `matmul` 使用 64 阶方阵。运行方法见[验证指南](validation.md)。

下表记录 Windows x64、Ryzen 7 7840HS、MSVC 19.44 Release 上开发版的首轮基准。固定逻辑处理器 4，每项取 9 批中位数，单位为每次调用的微秒。数组输出包含分配成本。Python 和 C++ 分别计时，两者的差值会受测量波动影响。

| 函数 | C++ float32 | C++ float64 | Python float32 | Python float64 |
| --- | ---: | ---: | ---: | ---: |
| `sum` | 7.87 | 7.33 | 11.44 | 10.10 |
| `dot` | 8.36 | 13.75 | 12.96 | 18.25 |
| `norm` | 22.68 | 21.95 | 29.52 | 28.41 |
| `matvec` | 8.48 | 15.20 | 14.82 | 17.00 |
| `matmul` | 587.84 | 1223.58 | 639.44 | 1113.20 |
