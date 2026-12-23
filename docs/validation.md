# 精度验证与性能基准

这里的误差和耗时来自指定样本。它们用于发现回归，不能给出所有浮点输入的误差上界，也不代表其他机器的性能。

## Core 验证

[C++ 测试](../tests/cpp/test_core.cpp) 只链接 `radix::core`，检查数值特征、实数与复数存储、对齐、深拷贝、移动、空视图、步长和尺寸溢出。[Python 测试](../tests/python/test_core.py) 对照 NumPy 检查浮点边界，验证原生结果的首地址、切片生命周期以及跨语言异常类型。

完成 README 中的构建与安装后，可以单独运行这两组测试。

```sh
ctest --test-dir build/native -C Release -R "^radix[.]core$" --output-on-failure
python -m pytest -q tests/python/test_core.py
```

## 独立的精度检查

先在当前 Python 环境中安装 `python -m pip install -e ".[test,accuracy]"`。额外依赖 gmpy2 只用于访问 MPFR。以下命令中的 `python` 指这个环境的解释器。

```sh
python -m pytest -q tests/python accuracy/test_check.py
python accuracy/check.py --seed 2026 --samples 4096 --json build/reports/accuracy.json
```

[检查程序](../accuracy/check.py) 使用 256 位 MPFR 运算，从实际输入的二进制值建立参考。正逆 FFT 各自与直接计算的离散傅里叶变换对照，逐个检查实部和虚部。基准样本覆盖极值、次正规数、2 的幂及相邻值、强相消、混合数量级、矩阵分块边界和滤波边缘。`--samples` 只控制每种类型额外生成的随机开方输入。

报告包含最大与平均绝对误差、最大相对误差、最大 ULP 距离、最差 ULP 样本标识和首个失败样本。出现超限、非预期的非有限结果或空测量时返回非零退出码。

- 绝对误差和相对误差以高精度参考值为基准。参考值为零时不计算相对误差。
- ULP 距离按目标格式中相邻可表示数字的步数计算，参考值先舍入到 binary32 或 binary64。正负零在距离上相同，开方的零符号另行检查。0 ULP 与非零绝对误差可以同时出现。
- `ε` 表示目标格式 1.0 到下一个可表示数字的间距，`δ` 表示最小正次正规数。下表为这套测试样本的验收条件。

| 接口 | 判定条件 |
| --- | --- |
| `core.constants` | π、2π、e、ln 2、√2 与 MPFR 分别舍入到两种目标精度后均相差 0 ULP |
| `sqrt` | 0 ULP，另检查正负零、无穷大和 NaN |
| `norm` | 不超过 4 ULP |
| `sum`、`dot`、`matmul`、`correlate2d` | 不超过 2 ULP，且绝对误差不超过 `8 ε S + δ`。S 为各项绝对值之和，点积类运算使用乘积绝对值之和 |
| `fft`、`ifft` | 每个分量绝对误差不超过 `16 ε max(1, log₂N) S + δ`。S 为所有输入实部和虚部绝对值之和，逆变换时再除以 N |

频域分量接近零时，很小的绝对偏差也可能对应较多 ULP。因此 FFT 报告 ULP，同时用输入规模与蝶形级数控制验收阈值。检测器本身的正负零、邻近值、相消和错误符号测试见 [test_check.py](../accuracy/test_check.py)。

## 基准复现

按 [README](../README.md) 开启 `RADIX_BUILD_BENCHMARKS` 并构建 Release 版本。原生程序独立输出 CSV，也可以由 [Python 测量脚本](../benchmarks/run.py) 合并两组结果。

```powershell
$bench = "build/native/benchmarks/Release/radix_bench.exe"
& $bench --quick
python benchmarks/run.py --native $bench --json build/reports/baseline.json
python benchmarks/run.py --native $bench --compare build/reports/baseline.json --json build/reports/current.json
```

Linux 单配置生成器下可使用以下命令。

```sh
python benchmarks/run.py --native build/native/benchmarks/radix_bench --json build/reports/baseline.json
```

- 每种精度测量零缓冲区、标量开方、批量开方、求和、点积、范数、矩阵乘法、二维互相关和正逆 FFT。两个入口共 40 项。向量长度 4096，矩阵边长 64，互相关核为 3×3。
- 输入预先生成。每项预热 3 次，按批次耗时倍增调用次数，目标至少 8 ms，记录 9 批的每次调用耗时中位数和最小值。`--quick` 改用 1 ms 和 3 批，只用于检查流程。两种模式不能混合比较。
- 原生计时包含返回结果分配和 FFT 旋转因子生成。Python 计时覆盖整个公共调用，包括数组检查、绑定、GIL 操作和结果封装。两组计时独立采样，直接相减无法可靠估计绑定开销。
- JSON 记录构建信息、调用次数、每秒调用数和计时。点积与矩阵乘法另给出按 `2N`、`2N³` 计算的名义 GFLOP/s，不计补偿操作。`speedup` 为上次中位耗时除以本次中位耗时。比较时保持处理器、编译器、负载与输入规模一致。

## v0.2.0 本机检查记录

Windows x64、MSVC 19.44 Release、Python 3.12、NumPy 2.5.5、MPFR 4.2.2。默认种子下共检查 16,876 个数值分量，不计单独检查的特殊值。常量、开方、求和、点积、矩阵乘法和二维互相关在这批样本上的最大距离均为 0 ULP。范数单精度为 2 ULP，双精度为 1 ULP。正逆 FFT 的最大分量绝对误差均在上述阈值内。

本机一次完整基准中，`zeros` 的 C++ 测量包含 4096 个实数的对齐分配、清零和释放。单精度与双精度耗时中位数分别为 0.392 μs 和 0.649 μs。Python 调用 `core.zeros` 的对应中位数为 3.845 μs 和 3.767 μs，包含参数处理与数组封装。

下表对比同一次重构中的两种累加实现。前一版使用输入精度下的补偿加法，后一版提升单精度乘法与累加精度，并为双精度增加 FMA 乘积残差补偿。两次均为完整模式，时间为 C++ 64×64 矩阵乘法中位数，每种精度有 216 个矩阵精度对照值。

| 类型 | 调整前最大 ULP | 调整后最大 ULP | 调整前耗时 | 调整后耗时 |
| --- | ---: | ---: | ---: | ---: |
| float32 | 1388 | 0 | 1.486 ms | 1.408 ms |
| float64 | 49 | 0 | 1.450 ms | 3.183 ms |

本版保留精度较高的标量实现。双精度补偿的开销值得后续在不同 CPU 上重复测量。单次小幅的耗时差异可能来自系统负载。

[CI 工作流](../.github/workflows/ci.yml) 配置了 Windows 和 Linux 上的原生测试、Python 测试、精度检查和快速基准。耗时不作为共享运行器的通过条件。
