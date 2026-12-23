# 精度验证与性能基准

[0.4.0.dev4 对照报告](comparison-quantized.md) 包含系数量化实验、普通和小输入耗时、标量依赖测试、数组性能与 MPFR 精度。历史结果见 [dev3 极小极大逼近](comparison-minimax.md)、[dev2 融合乘加](comparison-fma.md) 和 [dev1 对数与幂](comparison-0.4.md)。

## 自动测试

按 [README](../README.md) 的步骤构建 C++，再安装 `python -m pip install -e ".[test,accuracy]"`。下文的 `python` 指该环境的解释器。

```sh
ctest --test-dir build/native -C Release --output-on-failure
python -m pytest -q tests/python accuracy/test_check.py
python accuracy/check.py --seed 2026 --samples 4096 --json build/reports/accuracy.json
python accuracy/check.py --stress --seed 728 --samples 32000 --json build/reports/stress.json
```

- [C++ 测试](../tests/cpp) 独立链接 Core、基础算术和初等函数。覆盖存储边界、对齐、复制与移动、随机浮点位模式、余数、特殊值以及大角度归约。
- [Python 测试](../tests/python) 检查数值、形状、类型提升、广播、非连续输入、跨语言异常和原生数组生命周期。
- [数值类型测试](../tests/python/test_numbers.py) 对照 Python 原生整数和精确分数，覆盖 6000 位十进制往返、带符号除法、进借位、定点舍入和溢出。
- [后端测试](../tests/cpp/test_backend.cpp) 将 0 至 129 个元素的批量结果逐项与标量比较，包含偏移地址、非有限数、广播和所有尾部长度。CTest 还分别启动关闭 FMA 和关闭全部 SIMD 的进程。
- [验证工具自测](../accuracy/test_check.py) 核对 ULP 距离、特殊值分类、公开函数的覆盖范围，用 1536 位 MPFR 重算 1280 位 2/π 常量表，用 256 位 MPFR 复核对数与指数的查找表以及 6 组余项多项式系数。逐组核验高精度误差的交错符号与等幅程度，在另外 1,025 个网格点比较直接舍入和离散优化后的加权误差。额外检查标量快速路径与向量结果的一致性、对数分段点、接近 1 的大指数幂、三角归约切换点与反三角函数端点。
- [CI](../.github/workflows/ci.yml) 配置了 Windows 和 Linux 上的构建、测试、精度检查和快速基准。共享运行器的耗时不作为通过条件。

## 精度判定

[检查程序](../accuracy/check.py) 通过公开 Python 接口调用原生数组内核，使用 gmpy2 的 256 位 MPFR 运算独立求参考值。输入以实际的 binary32 或 binary64 值为准。随机位模式覆盖不同数量级，另取次正规数、正负零、无穷大、NaN、2 的幂及相邻数、指数溢出边界、接近 1 的大指数幂、π/2 的倍数和角度归约分界点。`--samples` 控制每组随机输入的数量，固定边界样本始终保留。

ULP 距离为实际结果与舍入到目标格式的参考值之间的可表示步数。有限数另报告相对于高精度参考的绝对误差均值、最大绝对误差和最大相对误差。参考值为零时跳过相对误差。0 ULP 与非零绝对误差可以同时出现。

`--stress` 单独运行双精度压力测试，不改变默认标准库对照的输入集。每组 32,000 项时，共检查 1,472,000 个结果。包含 576,000 个指数函数输入，覆盖查表切换点两侧、极小输入、次正规数和饱和区间。其余 896,000 项覆盖接近 1 的底数、逼近上溢及下溢边界的幂、超大角度、π/2 倍数两侧及反三角函数。NumPy 的 `log2` 只用于选取接近边界的输入指数，最终目标值由 MPFR 计算。

NaN 检查分类，无穷大检查符号。目标结果为零时，实际结果必须是相同符号的零。非有限结果计入总数和失败数，绝对误差等统计只使用有限结果对。超限或缺少有限样本时程序返回非零退出码，报告记录第一个失败样本和最大 ULP 对应的十六进制输入。

| 函数 | 样本允许的最大 ULP 距离 |
| --- | ---: |
| 五个数学常量、全部 `arithmetic` 运算、`sqrt` | 0 |
| 指数、对数、幂、三角与反三角函数 | 1 |

## 与标准库对比

`python -m benchmarks.compare --native <原生对照程序> --json build/reports/compare.json` 在同一进程内成对测量 C++ 入口，再对相同的精度样本分别求出 Radix 标量、标准库和 Radix 数组结果。附加 `--stress --seed 728 --samples 32000` 可对比压力样本，计时仍使用普通有限输入。`--quick` 仅缩短计时。报告的 `backend` 和 `fma` 记录原生程序实际选中的路径。具体构建方式和结果解读见 [dev4 报告](comparison-quantized.md)。

单独运行 `radix_compare --chain` 可测量 16 个双精度初等函数的连续依赖调用，结果为 CSV。每次用上一个输出乘以 2⁻¹⁰⁰ 再加到下一项输入。输入为零时预先换成 2⁻¹⁵。开始计时前，两端都验证该扰动舍入后不会改变任何输入。每个链长 4,096，每批重复多条链。耗时包括这对额外的乘加与函数调用，适合比较同一测试下的相对变化。

`radix_compare --near` 单独测量 12 个函数的双精度标量调用。对数和幂的底数在 1 附近，`log1p` 与其他函数的自变量在 0 附近，偏移量的绝对值小于 2⁻⁸。`pow` 的指数仍逐项变化。该模式用于观察快速路径，结果不能代替常规输入计时。

`python -m accuracy.compare_polynomials` 在 4,097 个均匀网格点上比较同次数 Taylor 与 Remez 的逼近误差，最后两列分别给出直接舍入和优化后的双精度系数在乘回三次因子后的误差。

## 基准复现

开启 `RADIX_BUILD_BENCHMARKS` 并构建 Release 版本。[原生程序](../benchmarks/native.cpp) 单独运行时输出 CSV，[测量脚本](../benchmarks/run.py) 可合并 C++ 和 Python 的结果。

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

每个运算分别测量标量和 4096 元素的连续数组，另测一次 4096 元素对齐缓冲区的分配、清零和释放。两种精度、两个调用入口共 212 项。两端使用相同的预生成输入，脚本会核对操作名称、规模和精度是否一一对应。

每项预热 3 次，调用次数按批倍增，目标每批至少 8 ms。记录 9 批的单次耗时中位数和最小值。`--quick` 改用 1 ms 和 3 批，只用于检查流程。两种模式不能混合比较。

C++ 数组耗时含返回结果分配与释放。Python 计时包括输入转换、绑定、GIL 操作和数组封装。单精度标量使用 NumPy 标量以保留格式，双精度标量使用 Python `float`。两条调用路径的耗时差不能直接解释为绑定成本。JSON 的 `speedup` 表示上次中位耗时除以本次中位耗时。比较时应保持输入、运行模式、处理器、编译器和系统负载一致。

## v0.3.0 本机记录

在 Windows x64、MSVC 19.44 Release、Python 3.12、NumPy 2.5.5、MPFR 4.2.2 上，默认种子 2026 的 288,144 个检查点全部通过。以 `--seed 830 --samples 12288` 复测的 796,048 个检查点也全部通过。两轮都包含相同的固定样本。

单精度有限样本的最大距离为 0 ULP。双精度最大距离为 4 ULP，出现在第二轮的 `tan`。靠近 29π/2 的 `0x1.6c6cbc45dc8dep+5` 会使普通角度消减损失有效位，这个输入已加入 C++ 回归测试。上述数据只反映所测样本，不能推导出所有输入的误差上界。

一次完整基准中，C++ 双精度调用的中位耗时如下。数组列是整批调用耗时。

| 函数 | 标量 | 4096 元素数组 |
| --- | ---: | ---: |
| `sqrt` | 127.2 ns | 534.0 μs |
| `exp` | 34.9 ns | 135.9 μs |
| `log` | 119.8 ns | 505.3 μs |
| `sin` | 42.7 ns | 174.3 μs |
| `pow` | 204.9 ns | 824.6 μs |

数据取自本机的一次运行。超大角度、特殊值和大范围广播会触发不同路径，需按实际工作负载另行测量。
