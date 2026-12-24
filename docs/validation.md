# 精度验证与性能基准

[0.4.0.dev18 特殊值与数组对数报告](comparison-log-repair.md) 对照 dev17 和 C++ 标准库，检查含特殊值的数组、同时保留 32 个结果时的波动以及长度 6 到 4,097 的单精度 `log`。

[0.4.0.dev17 小块缓存与极短对数报告](comparison-small-cache.md) 对照 dev16 和 C++ 标准库，分别测量缓冲区复用、长度 2 和 3 的单精度 `log` 及成批保留结果的耗时。

[0.4.0.dev16 极短数组与结果保留报告](comparison-retained-buffers.md) 对照 dev15 和 C++ 标准库，测量长度 1 到 3 的双精度 `acos`，并分别保留 8、32、64、128 个返回结果，检查分配开销。

[0.4.0.dev15 分配与尾部处理报告](comparison-allocation.md) 对照 dev14 和 C++ 标准库，区分连续释放与同时保留结果的成本，并通过预分配输出复测 `log1p`。

[0.4.0.dev14 极短数组报告](comparison-tiny-arrays.md) 对照 dev13 和 C++ 标准库，分别列出长度 4 到 6 的双精度 `acos`、单精度短数组 `log` 以及 `log1p`、`atan2` 的三版本复测结果。

[0.4.0.dev13 短数组与反三角函数报告](comparison-short-arrays.md) 对照 dev12 和 C++ 标准库，列出十五项数组运算、不同长度的 `log` 及多组 `acos`、`atan` 输入的配对结果。

[0.4.0.dev12 数组性能报告](comparison-arrays.md) 对比 dev11、dev12 和 C++ 标准库的十五项数组运算，单独检查数组长度、取值范围和异常元素对 `log` 的影响。

[0.4.0.dev11 连续调用报告](comparison-throughput.md) 对比 dev9、dev10、dev11 和标准库，区分连续调用、串行依赖链和数组吞吐量，并复核接近 1 的 `log10`。

[0.4.0.dev10 标量延迟报告](comparison-scalar.md) 分别对照 `exp`、`log` 和 `log10` 的串行依赖链与独立调用，包含误差预算、分格边界检查及复测命令。

[0.4.0.dev9 对照报告](comparison-fused.md) 给出指数、对数、幂及数组与 dev7、dev8、C++ 标准库的同机对照。历史结果见 [dev8 多字浮点](comparison-multiword.md)、[dev7 自适应舍入](comparison-adaptive.md)、[dev6 三角与对数](comparison-bounds.md)、[dev5 舍入与调度](comparison-rounding.md)、[dev4 系数量化](comparison-quantized.md)、[dev3 极小极大逼近](comparison-minimax.md)、[dev2 融合乘加](comparison-fma.md) 和 [dev1 对数与幂](comparison-0.4.md)。

## 自动测试

按 [README](../README.md) 的步骤构建 C++，再安装 `python -m pip install -e ".[test,accuracy]"`。下文的 `python` 指该环境的解释器。

从仓库根目录运行[分级验证](../accuracy/verify.py)。修改原生代码后，先重新编译 C++ 目标并重新安装 Python 扩展，以便测试同一份代码。

| 级别 | 命令 | 覆盖范围 |
| --- | --- | --- |
| 日常 | `python -m accuracy.verify` | CTest、Python 接口、186 个固定舍入边界 |
| 专项 | `python -m accuracy.verify focus` | 指数、对数和幂，含解析预算、分段边界、129 个固定输入和 256 个筛选难例 |
| 三角专项 | `python -m accuracy.verify focus --group trig` | 三角和反三角，含归约、端点、57 个固定输入和 224 个筛选难例 |
| 完整 | `python -m accuracy.verify full` | 全部自测、禁用 SIMD 的接口测试、两类固定边界与 1,920 个筛选难例、常规及完整压力组、关闭 FMA 的边界及另一种子的 376,832 个压力结果 |

各级可独立运行。专项每个函数从 8,192 个候选中取 32 个，完整验证从 131,072 个候选中取 128 个。完整验证会检查标量和数组对参考值的偏差数，在固定的常规和压力样本上要求保持 dev8 的零偏差记录。通用精度阈值仍见下表。输出按级别放在 `build/reports` 中，重复运行覆盖同名报告。用 `--build` 和 `--out` 指定构建目录和报告根目录。常规 CI 另保留验证工具自测、缩小的无 FMA 压力检查和基准冒烟测试，可在 GitHub Actions 手动选择完整验证。

也可以独立运行下列组件。

```sh
ctest --test-dir build/native -C Release --output-on-failure
python -m pytest -q tests/python accuracy/test_check.py
python accuracy/check.py --seed 2026 --samples 4096 --json build/reports/accuracy.json
python accuracy/check.py --stress --seed 728 --samples 32000 --json build/reports/stress.json
```

- [C++ 测试](../tests/cpp) 独立链接 Core、基础算术和初等函数。覆盖存储边界、对齐、复制与移动、随机浮点位模式、余数、特殊值以及大角度归约。
- [自适应舍入测试](../tests/cpp/test_adaptive.cpp) 直接调用多字浮点区间和整数区间，强制覆盖多轮加精，检查 `atan2` 极小比值、幂的精确中点、指数的上下溢和对数的相消。另用 [BigInt 独立核对多字浮点运算](../tests/cpp/test_multiword.cpp)，覆盖 512 组随机有效数、相消、对齐丢位、倒数、次正规中点及溢出判定。
- [Python 测试](../tests/python) 检查数值、形状、类型提升、广播、非连续输入、跨语言异常和原生数组生命周期。
- [数值类型测试](../tests/python/test_numbers.py) 对照 Python 原生整数和精确分数，覆盖 6000 位十进制往返、带符号除法、进借位、定点舍入和溢出。
- [后端测试](../tests/cpp/test_backend.cpp) 将 0 至 129 个元素的批量结果逐项与标量比较，包含偏移地址、非有限数、广播和所有尾部长度。CTest 还分别启动关闭 FMA 和关闭全部 SIMD 的进程。
- [验证工具自测](../accuracy/test_check.py) 核对 ULP 距离、特殊值分类、公开函数的覆盖范围，用 1536 位 MPFR 重算 1280 位 2/π 常量表，用 256 位 MPFR 复核三角、对数与指数的查找表、6 组余项多项式系数以及 4 组双字系数。逐组核验高精度误差的交错符号与等幅程度，在另外 1,025 个网格点比较直接舍入和离散优化后的加权误差。额外检查标量快速路径与向量结果的一致性、对数分段点、接近 1 的大指数幂、三角归约切换点、反三角分段边界与端点、全部 1,024 个非负指数上各三个有效数的正弦、余弦和正切。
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

## 解析误差界

运行 `python -m accuracy.bounds`。它使用 MPFR 定向舍入检查 FMA 路径的 1,024 个对数分段、512 个指数分段和 1,025 个反正切表项，另查通用路径的 256 个对数分段和 32 个指数分段、512 组角度常数、反三角分段系数及多字常量，再用精确有理数复核误差预算。不等式不成立时检查会失败。公式和适用条件见 [FMA 端点判定](fused-rounding.md)及[多字浮点与自适应舍入](multiword-rounding.md)。

## 舍入中点专项检查

先编译下文的原生对照程序。使用 Visual Studio 的多配置构建时，可运行以下命令。

```sh
python -m accuracy.rounding --native build/native/benchmarks/Release/radix_compare.exe --samples 131072 --keep 32 --seed 1701 --json build/reports/rounding.json
```

[检查程序](../accuracy/rounding.py) 对 16 个初等函数分别生成 binary32 和 binary64 输入。先用 96 位 MPFR 估计每项结果到相邻浮点数中点的距离，按间距归一化。每个函数、每种精度保留最近的 32 项。这样能主动寻找舍入困难的输入，偏差占比不能用作普通输入的错误概率。

加上 `--focused --samples 262144 --keep 128 --seed 472` 可单独测试 7 个双精度函数。角度取自 [−4096,4096)，其中四分之一改取小角度。对数从 [0.5,2) 取值，其中一半改用接近 1 的数，`log1p` 将其减 1。该检查包含回退路径。

加上 `--trig --samples 196608 --keep 128 --seed 1747` 可测试七个双精度三角和反三角函数。三角输入从 [−8,8) 取值，四分之一乘 2⁻¹⁰，另四分之一乘 2ᵏ，k 从 20 到 1020。`asin`、`acos` 和 `atan2` 的参数取自 [−1,1)，`atan` 取自 [−4,4)。`--trig` 对入选的 896 项要求标量与数组都匹配定向 MPFR 的舍入结果。

`--edges` 固定检查 57 项。用级数的首个修正项构造七个函数各三个相邻输入，核对真值到最近中点的距离小于 2⁻⁴⁰ 个浮点间距。另有 36 个 `atan2` 极小比值用例，覆盖次正规中点两侧。该模式同样要求逐项匹配，忽略随机搜索参数。

`--power --samples 131072 --keep 128 --seed 1747` 从八个指数、对数和幂函数各自的候选集中选取 128 个靠近舍入中点的输入。底数覆盖 1 两侧，指数包含普通、极小和接近上下溢的值。`--power-edges` 固定检查 129 项，包含正负底数、整数与分数指数、精确中点、溢出、下溢和相邻的可表示输入。两个模式都要求标量与数组逐项匹配参考值。

每个保留项都单独用 [MPFR 的向下和向上舍入](https://www.mpfr.org/mpfr-current/mpfr.html#Rounding) 计算上下界，再将两端按目标 IEEE 格式舍入到最近值，中点取偶数。如果不一致，就从 64 位工作精度开始逐次翻倍，最多 4096 位，仍无法判定则报错。结果区分正负零，NaN 按类别判断。`retries` 记录需要提高 MPFR 精度的输入数，与 C++ 内核二次计算的次数无关。

程序逐项比较 Radix 标量、标准库与 Radix 数组，分别报告偏离参考值的项数。Radix 的有限结果偏差超过 1 ULP、特殊值错误或标量与数组不一致都会报错。历史误差样本在 [回归测试](../accuracy/test_check.py) 中另行要求逐位匹配。

## 与标准库对比

`python -m benchmarks.compare --native <原生对照程序> --json build/reports/compare.json` 在同一进程内成对测量 C++ 入口，再对相同的精度样本分别求出 Radix 标量、标准库和 Radix 数组结果。附加 `--stress --seed 728 --samples 32000` 可对比压力样本，计时仍使用普通有限输入。`--quick` 仅缩短计时。报告的 `backend` 和 `fma` 记录原生程序实际选中的路径。具体构建方式和结果解读见 [dev8 报告](comparison-multiword.md)。

`radix_compare --elementary` 仅测双精度的 16 个初等函数。`radix_compare --entry` 只测 9 个有短路径的标量入口。除 `pow(x, 1)` 外，测试输入按 2⁻⁸⁰ 缩小，函数能在少量判断后返回。这项测量包括驱动的间接调用、实参读取、分派、内核判断和结果写入，不单独计量某条指令。

单独运行 `radix_compare --chain` 可测量 16 个双精度初等函数的连续依赖调用，结果为 CSV。每次用上一个输出乘以 2⁻¹⁰⁰ 再加到下一项输入。输入为零时预先换成 2⁻¹⁵。开始计时前，两端都验证该扰动舍入后不会改变任何输入。每个链长 4,096，每批重复多条链。耗时包括这对额外的乘加与函数调用，适合比较同一测试下的相对变化。

`radix_compare --near` 单独测量 12 个函数的双精度标量调用。对数和幂的底数在 1 附近，`log1p` 与其他函数的自变量在 0 附近，偏移量的绝对值小于 2⁻⁸。`pow` 的指数仍逐项变化。该模式用于观察快速路径，结果不能代替常规输入计时。

`radix_compare --large` 单独测量 `sin`、`cos`、`tan` 的双精度标量调用。每组 4,096 个符号随机的角度，有效数在 (1,2)，一半指数在 12 到 19，另一半在 20 到 1023。两类输入分别测试二次归约和定点归约。

`radix_compare --midpoint` 只测 `--edges` 的 21 个相邻输入。每个函数用三个值反复调用标量接口，可观察极难舍入时高精度计算的代价。该模式不代表常规输入的平均耗时。

`python -m accuracy.compare_polynomials` 在 4,097 个均匀网格点上比较同次数 Taylor 与 Remez 的逼近误差，最后两列分别给出直接舍入和优化后的双精度系数在乘回三次因子后的误差。

### 版本间交替计时

[批次控制程序](../benchmarks/interleave.py) 让不同构建在同一处测试轮流执行，每次只运行一个构建的一批计时。程序使用管道同步，在不同进程间传递的令牌、校准和 CSV 输出都不占用计时区间。每批结束后翻转顺序，每轮也翻转最先运行的顺序。一次完整运行的参数、测量代码和输入都应相同，因此对照的旧静态库也需要配套头文件，并且用新版 `benchmarks/compare.cpp` 重新编译驱动。

```sh
python -m benchmarks.interleave path/to/previous/radix_compare path/to/current/radix_compare --rounds 6 --out build/reports/paired
```

输出文件名中依次为从零开始的构建序号、测试模式和轮次。默认是 `full`，可用 `--mode` 选择 `entry`、`chain`、`near`、`large`、`midpoint`、`elementary` 或 `quick`。最后一种仅检查流程。比较前还应分别检查两个程序内部的标准库耗时。如果同一段基准的耗时也有很大差异，仅凭跨进程耗时无法判断实现变化带来的增益。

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
