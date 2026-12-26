# 0.5.0.dev19 的运算语义与精度

这一版先补基础运算和设备接口。现有实数内核的精度门槛保持不变。下表按 Python 公开名称统计，双输出函数按一个名称计，`ldexp` 和 `scalbn` 分别计入。

| 模块 | 逐元素入口 | 主要变化 |
| --- | ---: | --- |
| `arithmetic` | 40 | 三参乘后加、显式 FMA、取整、余数、符号、极值、比较、布尔逻辑和选择 |
| `elementary` | 31 | `cbrt/hypot`、分解与缩放、双曲函数及反函数、`sinpi/cospi/sincos` |
| `complex` | 32 | 分量提取、幂、指数和对数变体、三角和双曲函数及反函数 |

另有 `BigInt`、`FixedPoint`、复数 `dot/vdot/matmul`。完整入口见 [API 速查](../README.md#api-速查)。

## 三个需要保留的数值性质

1. `multiply_add(x, y, z)` 先按三个值决定共同类型，乘法和加法各舍入一次。`fma` 只在最后舍入。逐节点写出的 `x*y + z` 在乘法节点按前两个值的类型舍入。
2. `complex.sqrt`、`complex.log` 等入口对延迟实数输入先按子图规则求值，再转入复数域。`sqrt(-1+0j)` 取 `+1j`，`sqrt(-1-0j)` 取 `-1j`。实数 `elementary.sqrt` 拒绝复数输入。
3. 复数除法对可能溢出的中间量按二的幂缩放。设 `M` 为分量类型的最大有限值，`(M+Mi)/(1+i)` 得到 `M+0i`。设备开方先判定无穷、NaN 和有符号零，`sqrt(+∞+0i)` 得到 `+∞+0i`。

```python
import numpy as np
from radix import arithmetic as ar, complex as cx, elementary as el, tensor as t

x = np.array([1 + 2**-23], "f4")
y = np.array([1 - 2**-23], "f4")
z = np.array([-1.0], "f8")
assert ar.multiply_add(t.lazy(x), y, z).eval()[0] == -2**-46
assert (t.lazy(x) * y + z).eval()[0] == 0
assert ar.fma(x, y, np.float32(-1))[0] == -2**-46
assert cx.sqrt(t.lazy(np.array([-1.0], "f4"))).eval()[0] == 1j
```

## 掩码、类型与输出

- 主机上的标量和零维逐元素结果返回对应的 Python 标量，其他形状返回 NumPy 数组。浮点值输入按 [Core 类型规则](core.md#存储与精度)提升。Python 的 `int` 和 `float` 会引入双精度。要保留单精度，可显式使用 `np.float32`。
- 比较、`isfinite/isnan/isinf/signbit`、`logical_and/or/xor/not` 返回布尔掩码。复数支持相等和不等比较，大小关系和极值没有定义。`& | ^ ~` 组合掩码，`any/all` 做归约。数组没有隐式真值。
- `where(condition, x, y)` 要求布尔条件，三个输入共同广播，仅两个候选值决定结果精度。两侧表达式都可能执行。若有定义域限制，可在调用数学函数前先用 `where` 选择安全输入。
- `round` 的中点远离零，`rint` 的中点取最近偶数。`fmod` 的商向零截断，`remainder` 对应 `floor_divide`，`ieee_remainder` 的商取最近偶数。`minimum/maximum` 传播 NaN，`fmin/fmax` 忽略单侧 NaN。两个零比较时，下界优先负零，上界优先正零。
- `frexp` 返回浮点尾数和 `int32` 指数数组，`ldexp/scalbn` 只接受整数指数。上传 `int32` 指数数组时，`gpu.asarray` 保持其类型。`modf` 返回小数部分和整数部分，`sincos` 返回正弦和余弦，`divmod` 返回向下取整商和对应余数。`out=(a, b)` 的两个目标必须各自匹配结果，不能覆盖同一存储区域。设备上的两个目标若共享同一分配，会保守地拒绝写入。
- `tensor.lazy` 借用数组，求值前可以改值。改变被借用数组的形状或类型会触发检查。`astype` 默认要求安全转换，改变类型前先完成前一子表达式的舍入。`tensor.fuse` 支持多个返回值，类型变化和多返回值可能拆成多次计算。

```python
import numpy as np
from radix import arithmetic as ar, elementary as el, tensor as t

@t.fuse
def clean(x):
    return ar.where(ar.isfinite(x), x, np.float32(0))

x = np.array([-0., 0., np.inf, np.nan, 1.5], "f4")
a = clean(x)
m, e = np.empty_like(a), np.empty(a.shape, "i4")
el.frexp(a, out=(m, e))
np.testing.assert_array_equal(el.ldexp(m, e).view("u4"), a.view("u4"))
```

C++ 的 [操作表](../include/radix/core/program.hpp)记录参数数量、数域和结果类型规则。使用 [`tensor::apply`](../include/radix/tensor/apply.hpp) 可从数组视图得到带类型的结果。`radix::Mask` 是字节掩码，指数结果使用 `std::int32_t`。低层 `Program` 使用同类型寄存器，转换和不同结果类型在数组边界处理。

## GPU 驻留数组与归约

```python
import numpy as np
from radix import arithmetic as ar, gpu, tensor as t

for status in gpu.backend_status():
    print(status.backend, status.built, status.available, status.reason)
for d in gpu.devices():
    print(d.name, gpu.explain("divide", "f4", device=d, layout="strided"))
    if not d.supports("mean", "f4"):
        continue
    x = gpu.asarray(np.arange(12, dtype="f4").reshape(3, 4), device=d)
    v = x[::-1, ::2].T
    storage = gpu.zeros((2, 6), "f4", device=d)
    dst = storage[:, ::2]
    ar.where(ar.isfinite(v), v, np.float32(0), out=dst)
    rows = gpu.empty((2,), "f4", device=d)
    assert t.mean(dst, axis=1, out=rows) is rows
    np.testing.assert_array_equal(rows.numpy(), [4., 6.])
```

- `gpu.explain` 按运算、计算类型、设备和布局查询。短名称 `sqrt` 查询通用指令，`elementary.sqrt` 和 `complex.sqrt` 还会检查对应模块的数域规则。布局可选 `contiguous`、`strided`、`broadcast`。`result` 说明驻留输入在没有指定输出时的默认结果位置。`gpu.capabilities` 返回逐项查询结果。设备发现和静态能力查询无法预知每次编译、内存分配或实际形状的错误。
- 基本整数索引、切片、负步长、`None`、省略号、转置、连续重塑和只读广播共享底层所有权。布尔条件选择用 `where`。暂不提供高级索引收集。`copy()` 独立分配，`contiguous()` 必要时复制。跨设备需要显式下载和上传。
- 逐元素函数和二维矩阵乘法有驻留输入时默认返回驻留结果。主机输入配合 `device=` 默认返回主机结果。`out=` 必须与结果形状、类型匹配且可写，传入设备输出时要求同设备。输出复用保留目标对象，内部可以用设备临时区处理别名或打包切片。
- 实数支持 `sum/mean/prod/min/max/norm`，复数支持 `sum/mean/prod/norm`，复数范数返回实数。掩码支持 `all/any`。可指定负轴、轴元组和 `keepdims`。空组的和与范数为零，积为一，均值为 NaN，极值报错，`all` 为真，`any` 为假。
- 归约和向量点积默认返回主机结果。归约、点积与矩阵向量乘法均可指定 `out=`，点积要求零维输出。`sum` 保留设备补偿和主机合并，必要时复核舍入，设备输出会回传合并后的结果。点积的设备输出也经过主机合并。均值按需缩放，范数使用缩放平方和，乘积遵循组内逻辑顺序。

## 本机验证

Windows、Python 3.12.9、NumPy 2.5.5。NVIDIA GeForce RTX 4050 Laptop GPU 和 AMD Radeon Graphics 各有两个驱动入口。下列本地数据来自 Windows。另设的 [Apple CI](../.github/workflows/ci.yml) 要求检测到 Metal 设备，并独立检查运行时内核编译、实数 MPFR、复数 MPC 和张量精度。Metal 仅验证 FP32 与 complex64。

- 在首轮独立安装的 Windows CPython 3.12 wheel 上，Python 和精度测试通过 570 项。原生 CTest 通过 23 项，独立 CMake 安装使用方通过 7 项。另行关闭所有 GPU 后端和 SIMD 构建，设备发现、张量和单线程张量测试均通过。
- 对原有 51 组操作复跑 dev18 审查中的 1,224 种调用，沿用 FP32 和 FP64 两档分量精度。1,176 种返回预期结果，48 种复数 `min/max` 请求均按约定拒绝。另对本版 103 个逐元素入口检查了两种精度下的延迟输入和非连续输出。接口检查的容差与下列高精度测试分开。
- dev18 与 dev19 的 [CPU 对照](../benchmarks/core_accuracy.py) 在 542,086 个共同样本上未发现变化。原有 MPFR 常规检查 296,786 项，压力检查 47,104 项，两组最大 ULP 均为 0。关闭 SIMD 重跑常规检查，关闭 FMA 并更换种子重跑压力检查，最大 ULP 仍均为 0。六组舍入中点和边界测试覆盖 1,914 项，标量及批量结果均与参考相符。
- [张量 MPFR 数据](accuracy-tensor-dev19.csv)包含求和、65,539 项点积、矩阵向量乘法、实数与复数矩阵乘法、复数点积和共轭点积。每个 GPU 入口核对 3,676 个实数分量，合计 14,704 个，未发现不一致。CSV 的 `results` 按结果个数计，复数的两个分量分别核对。

[逐函数数据](accuracy-dev19.csv)使用 256 位 MPFR/MPC。每个入口、每种精度对 11 个实数运算各取 1,024 对或组输入，对 21 个复数运算各取 1,029 组输入。实数列为最大 ULP。复数列取 `abs(结果 − 参考) / (eps × max(1, abs(参考)))` 的最大值，`eps` 为分量类型的机器精度。

| 执行入口 | FP32 | FP64 | complex64 | complex128 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 2 | 2 | 2.4415 | 2.4453 |
| NVIDIA OpenCL | 2 | 2 | 3.1124 | 2.6250 |
| AMD OpenCL | 1 | 1 | 2.8452 | 2.2228 |
| NVIDIA CUDA | 2 | 2 | 3.1124 | 2.6250 |
| AMD HIP | 1 | 1 | 2.8452 | 2.2228 |

`fma` 在所有入口的本组样本上均为 0 ULP。新函数使用平台或设备数学实现，以上数据只适用于实测样本。次正规数、非有限值和复数分支切线附近仍需按设备验证。旧的自适应舍入内核和已有精度阈值继续独立测试。

安装测试及精度依赖后，可在仓库根目录复查。

```sh
python -m pytest -q tests/python accuracy/test_check.py accuracy/test_extended.py
python accuracy/check.py --json build/dev19/accuracy.json
python accuracy/check.py --stress --samples 1024 --json build/dev19/stress.json
python -m accuracy.extended --samples 1024 --csv build/dev19/extended.csv
python -m accuracy.tensor --csv build/dev19/tensor.csv
```
