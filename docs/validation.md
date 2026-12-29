# 精度验证与性能基准

[0.4.0 验证报告](release-0.4.0.md) 汇总正式版本结果和适用条件。开发期间的 19 篇专项报告见[历史索引](history/README.md)。

## 自动测试

按 [README](../README.md) 的步骤构建 C++，再安装 `python -m pip install -e ".[test,accuracy]"`。下文的 `python` 指该环境的解释器。

从仓库根目录运行[分级验证](../accuracy/verify.py)。修改原生代码后，先重新编译 C++ 目标并重新安装 Python 扩展，以便测试同一份代码。

| 级别 | 命令 | 覆盖范围 |
| --- | --- | --- |
| 日常 | `python -m accuracy.verify` | CTest、Python 接口、186 个固定舍入边界 |
| 专项 | `python -m accuracy.verify focus` | 指数、对数和幂，含解析预算、分段边界、129 个固定输入和 256 个筛选难例 |
| 三角专项 | `python -m accuracy.verify focus --group trig` | 三角和反三角，含归约、端点、57 个固定输入和 224 个筛选难例 |
| 扩展函数专项 | `python -m accuracy.verify focus --group extended` | 立方根、斜边、半圈角、双曲函数及反函数的分段边界和 MPFR 对照 |
| 线性代数专项 | `python -m accuracy.verify focus --group linalg` | C++ 与 Python 接口、精确有理数解、分块边界、跨线程舍入中点、正交性和残差 |
| 完整 | `python -m accuracy.verify full` | 全部自测、安装与独立链接、逐元素并行与别名检查、向量和矩阵精度、正交分解压力、单精度位模式抽查、多轮 MPFR 专项、关闭 SIMD 的接口测试、常规及完整压力样本、关闭 FMA 的复测 |

各级可独立运行。指数、对数、幂与三角专项每个函数从 8,192 个候选中取 32 个，完整验证从 131,072 个候选中取 128 个。扩展函数专项每组取 256 个难例。完整验证在固定的常规和压力样本上要求标量、数组和参考值零偏差。原生比较程序与 Python 包的版本必须相同。通用精度阈值见下表。报告默认放在 `build/reports`，用 `--build` 和 `--out` 指定构建目录和报告根目录。

### Python 接口

安装包提供 `py.typed` 和按模块划分的类型声明。[外部调用示例](../tests/typing/public.py)用严格类型检查确认标量、设备结果、表达式和 `out=` 的类型。`stubtest` 对照已安装扩展，检查动态生成的运算、导出名称和参数是否一致。可选的 `typing` 依赖仅用于开发。以下命令从仓库根目录运行。

```sh
python -m pip install ".[typing]"
python -m mypy --strict -p radix
python -m mypy --strict tests/typing/public.py
python -m mypy.stubtest radix.core radix.arithmetic radix.elementary radix.complex radix.linalg radix.tensor radix.gpu
```

### 按模块检查

只修改一个模块时，可以先用 CTest 标签定位问题。可用标签包括 `core`、`arithmetic`、`elementary`、`linalg`、`backend`、`accuracy` 和 `concurrency`。完整验证会另建空安装目录，用独立工程逐个链接公开的 CMake 目标。安装测试会按源码目录列出全部头文件，每个头文件使用独立的翻译单元，只从安装路径引用 Radix，从而检查漏装、包含顺序和传递依赖。

```sh
ctest --test-dir build/native -C Release -L backend --output-on-failure
python -m accuracy.installed --build build/native
```

项目默认使用 pytest 的 `--capture=sys` 捕获 Python 输出，原生驱动的信息直接写到进程输出。在启用严格句柄检查的 Windows 进程里，`--capture=fd` 会在测试阶段之间替换标准句柄。本机 AMD OpenCL 编译器曾在 `clBuildProgram` 期间触发 `0xc0000008`，调用栈经过 `amd_comgr_3.dll` 和 `GetConsoleMode`。排查时请保持标准句柄有效。库运行时不修改句柄或异常处理方式。

也可以独立运行下列组件。

```sh
ctest --test-dir build/native -C Release --output-on-failure
python -m pytest -q tests/python accuracy/test_check.py accuracy/test_extended.py accuracy/test_systems.py
python -m accuracy.linalg --backend --samples 1024 --json build/reports/linalg.json
python -m accuracy.orthogonal --stress --json build/reports/orthogonal.json
python -m accuracy.roots --native build/native/benchmarks/Release/radix_compare.exe --json build/reports/roots.json
python -m accuracy.rounding --native build/native/benchmarks/Release/radix_compare.exe --origin --json build/reports/origin.json
python -m accuracy.sweep32 --native build/native/benchmarks/Release/radix_sweep32.exe --stride 1 --json build/reports/sweep32.json
python accuracy/check.py --seed 2026 --samples 4096 --json build/reports/accuracy.json
python accuracy/check.py --stress --seed 728 --samples 32000 --json build/reports/stress.json
```

- [C++ 测试](../tests/cpp) 独立链接 Core、基础算术、初等函数、线性代数和张量计算模块。覆盖存储边界、对齐、复制与移动、随机浮点位模式、余数、特殊值以及大角度归约。
- [逐元素并行检查](../accuracy/parallel.py)在相同 SIMD 限制下对照单线程结果。它从公开接口和原生运算表获取算术、初等函数和复数运算，依次改变广播位置，并让每个形状、类型匹配的输入充当输出。实部和虚部分别逐位比较，区分正负零，允许 NaN 的内部编码不同。默认限制为 8 线程，分块长度为 1,021。命令 `python -m accuracy.parallel --csv build/reports/parallel.csv` 可独立运行。用 `--threads`、`--grain`、`--sizes` 和 `--simd` 调整测试。这个检查验证执行路径的一致性，数学精度由后面的 MPFR 和 MPC 对照检查。
- [并行与向量测试](../tests/cpp/test_linalg_backend.cpp)分别在 1 线程、4 线程、禁用 AVX-512 和禁用 SIMD 的进程中执行，检查跨段相消、极小乘积、非对齐行与填充、末块重算、配对内积、跨阶段同步和并发调用。线性代数专项和完整验证均启用 `--backend`，其中 504 个双精度矩阵样本专门检查配对、局部网格拒绝、逐行逐列缩放、非对称位数、带符号整数拆分、短段精确累加和长内维残差合并。单独复测可用 `python -m accuracy.linalg --backend --samples 1024`。性能见 [dev9 的 GEMM 实测](gemm-dev9.md)和[整库性能汇总](performance-dev12.md)。
- [向量和乘积](../accuracy/linalg.py)用 4,608 位 MPFR 累加宽指数、相消和分块矩阵样本。CPU 求和、内积、二范数、矩阵乘向量、向量乘矩阵和矩阵乘积的样本阈值为 0 ULP。
- [整数边界检查](../accuracy/roots.py)穷举单精度立方根规格化区间 `[1,8)` 的 25,165,824 个输入。对 `hypot`，固定第一条边遍历 `[1,2)` 的 8,388,608 种尾数，第二条边取最靠近首个舍入中点的值及其两个邻点，合计 25,165,824 对，含 1,200 个精确中点。标量和连续数组逐项对照整数判定，另记标准库偏差。这组测试只覆盖特定边界，完整输入空间还包括其他尾数组合。推导见[平方根与舍入](rounding-bounds.md#cpu-斜边和二范数)，其他指数、次正规数、符号和特殊值另有 [MPFR 对照](../accuracy/test_extended.py)。上面的命令使用 Windows 多配置路径。单配置构建时改用 `build/native/benchmarks/radix_compare`。
- [单精度扫描](../accuracy/sweep32.py)逐个检查 23 个一元函数实数定义域内的有限 binary32 位模式，包含正负零与有规定结果的边界。`--stride 1` 覆盖 79,121,350,667 个函数与输入组合，`verify full` 取步长 1009。用 `--ops exp2 log1p` 可以缩小范围。每个输入分别执行 Radix 标量、数组和独立的 binary64 标准库初筛。`sinpi` 与 `cospi` 先在半圈单位中归约。三者有分歧或初筛值接近单精度舍入中点时才调用有向 MPFR 复核。报告中的 `screen` 为初筛偏差，任一 `scalar` 或 `array` 偏差会使检查失败。未触发复核的位置仅代表交叉检查一致，不能视为全域正确舍入证明。
  本机 Windows x64 在默认分派、设置 `RADIX_DISABLE_AVX512=1` 和设置 `RADIX_DISABLE_FMA=1` 三种配置下分别完成了步长为 1 的扫描。每种配置触发 MPFR 4.2.2 复核 7,792 次，标量和数组结果均与复核一致，双精度初筛有 37 次偏差。关闭 FMA 的构建仍可用不依赖 FMA 的向量指令。
- [精确累加器](../tests/cpp/test_exact.cpp)对照任意精度整数，检查次正规数、溢出、商和平方根的舍入中点。[方程组测试](../accuracy/test_systems.py)用精确分数独立求解接近奇异的二进制有理数系统，比较行列式、逆、解、均值和复数除法。测试还覆盖行置换与指数跨度较大的右端项、几乎成比例的列、次正规行列式的舍入中点，以及用整数递推式独立求出的三对角矩阵逆。
- [正交分解](../accuracy/orthogonal.py)按矩阵规模和输入精度检查对称特征方程、QR 和 SVD 重构、左右正交性、奇异值和最小二乘。极端缩放、秩亏、空维度及指定截断值另见[矩形矩阵测试](../tests/python/test_orthogonal.py)与[对称矩阵测试](../tests/python/test_symmetric.py)。
- [复数初等函数](../accuracy/test_extended.py)对照 MPC 检查 `exp2` 的整段指数范围和相位切换点。计算参考值时，精度比输入格式的最大指数多 512 位。对指数、正余弦和双曲函数的溢出样本，逐个比较实部和虚部，防止一个分量溢出掩盖另一个分量的误差。
- `python -m pytest -q accuracy/test_extended.py -k complex` 覆盖单、双精度复数乘除和初等函数的逐分量舍入、用 `sincos` 的任一输出覆盖输入、实轴上的正负零和 `expm1` 实部严重相消。针对相消，取 `x = -log(cos(y))` 的浮点邻值，另对单精度构造 `x = y²/2`。参考计算分别使用 384 和 512 位 MPC，逐分量核对。原生测试也保留了无需 Python 的固定样本。
- [设备归约](../tests/python/test_backend_precision.py)覆盖实数范数、广播内积、共轭点积及跨主机复核。[均值测试](../tests/python/test_mean.py)包括先舍入再相除会丢失精度的反例。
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

## 实数与复数逐分量检查

[逐元素检查程序](../accuracy/elementwise.py)使用 [MPFR 实数参考值](../accuracy/real_inputs.py)和 [MPC 复数参考值](../accuracy/complex_inputs.py)，分别舍入到目标格式。它逐位比较自动分派、强制标量和 CPU 张量计划的结果。加上 `--devices` 后，在每台支持目标精度的设备上再测直接调用和常驻设备的张量计划。检查区分正零和负零，NaN 比较所在分量，忽略符号及载荷。用同一份脚本和相同的 NumPy、gmpy2 版本运行两次，每次分别加载待测的 Radix 安装。第一次保存输入与旧版结果，第二次先核对输入，再与独立计算的 MPC 或 MPFR 参考值比较。

```sh
python -m accuracy.elementwise --domain real --devices --samples 8192 --save build/real-before.npz --csv build/real-before.csv
python -m accuracy.elementwise --domain real --devices --samples 8192 --compare build/real-before.npz --csv build/real-after.csv --strict
python -m accuracy.elementwise --domain complex --samples 32768 --save build/before.npz --csv build/before.csv
python -m accuracy.elementwise --domain complex --samples 32768 --compare build/before.npz --csv build/after.csv --strict
python -m accuracy.elementwise --domain complex --devices --samples 4096 --csv build/devices.csv --strict
python -m accuracy.elementwise --domain complex --only polar --devices --samples 32768 --csv build/polar.csv --strict
```

用 `--device-index 0 2` 可只比较指定编号的设备。`--only arithmetic` 限定基本运算，`--only elementary` 限定初等函数。实数样本包含正常数、次正规数、无穷、NaN、整数幂、四分之一周期附近的输入和溢出边界。`floor_divide` 使用精确有理数求整商后舍入。`multiply_add` 和 `fma` 分别按两次和一次舍入验证。

[设备全域扫描](../accuracy/device_sweep.py)逐批比较 CPU 与设备的单精度输出，任何差异都会使程序以非零状态退出。默认跨步抽样，`--stride 1` 遍历每个实数定义域内所有有限的 binary32 输入。每个函数、每台设备至多用 MPFR 复核前 4,096 个差异，可用 `--audit` 调整数量。报告中 `mpfr` 是实际复核数。两端位模式一致的部分没有逐点经过 MPFR 认证。

```sh
python -m accuracy.device_sweep --devices 0 --ops sinpi cospi --stride 1 --json build/turns.json
python -m accuracy.device_sweep --stride 1 --json build/all-devices.json
```

在 Windows 11 上以 `--stride 1` 扫描 23 个单精度实函数。GeForce RTX 4050 Laptop GPU 的 OpenCL 和 CUDA、AMD Radeon Graphics（gfx1103）的 OpenCL 和 HIP 各检查 79,121,350,667 个结果。合计 316,485,402,668 次比较，含正负零在内，和 CPU 的逐位差异为 0。由于没有差异，这次扫描调用 MPFR 0 次。各函数的输入数与差异数见[扫描记录](measurements/elementary-f32-devices.csv)。

单独验证当前安装时可省去 `--compare`。跨版本对照要保持设备序号、采样数和所选运算一致。若需比较设备结果，保存和读取快照时都要加上 `--devices`。`inexact` 是与参考值不同的分量数，`max_steps` 是按浮点位模式排序的最大间距。跨版本比较中的 `improved` 与 `worse` 分别统计间距缩小和增大的数量。只要有一个分量或执行路径与预期不符，`--strict` 就会以非零状态退出。

样本包含乘积相消、次正规数中点、分支切线、单位圆附近的点和接近最大有限值的指数。对超大复数幂，参考计算先用高精度计算相位，单独判断各分量的溢出。`--only arithmetic` 只测复数乘除。`--only polar` 用 MPFR 直接舍入到目标精度，分别核对 `complex.abs` 与 `elementary.hypot`、`complex.angle` 与 `elementary.atan2`。两类样本都包含在默认检查中。通过有限样本不能证明整个定义域正确舍入。

## 解析误差界

运行 `python -m accuracy.bounds`。它使用 MPFR 定向舍入检查 FMA 路径的 1,024 个对数分段、512 个指数分段和 1,025 个反正切表项，检查双精度标量三种对数底数和 1,024 格指数表，另查通用路径的 256 个对数分段和 32 个指数分段、512 组角度常数、反三角分段系数及多字常量，再用精确有理数复核误差预算。不等式不成立时检查会失败。公式和适用条件见 [FMA 端点判定](fused-rounding.md)及[多字浮点与自适应舍入](multiword-rounding.md)。

## 舍入中点专项检查

先编译下文的原生对照程序。使用 Visual Studio 的多配置构建时，可运行以下命令。

```sh
python -m accuracy.rounding --native build/native/benchmarks/Release/radix_compare.exe --samples 131072 --keep 32 --seed 1701 --json build/reports/rounding.json
```

[检查程序](../accuracy/rounding.py) 对 16 个初等函数分别生成 binary32 和 binary64 输入。先用 96 位 MPFR 估计每项结果到相邻浮点数中点的距离，按间距归一化。每个函数、每种精度保留最近的 32 项。这样能主动寻找舍入困难的输入，偏差占比不能用作普通输入的错误概率。

运行 `python -m pytest -q accuracy/test_check.py -k single_midpoints` 可检查二次舍入。每个输入先由独立的有向 MPFR 求值确认 binary64 结果恰为两个相邻 binary32 数的中点，再与直接舍入到 binary32 的值逐位对照。测试覆盖标量、短数组、完整向量、尾部元素、次正规数、精确幂的取偶和负零。

加上 `--focused --samples 262144 --keep 128 --seed 472` 可单独测试 7 个双精度函数。角度取自 [−4096,4096)，其中四分之一改取小角度。对数从 [0.5,2) 取值，其中一半改用接近 1 的数，`log1p` 将其减 1。该检查包含回退路径。

加上 `--trig --samples 196608 --keep 128 --seed 1747` 可测试七个双精度三角和反三角函数。三角输入从 [−8,8) 取值，四分之一乘 2⁻¹⁰，另四分之一乘 2ᵏ，k 从 20 到 1020。`asin`、`acos` 和 `atan2` 的参数取自 [−1,1)，`atan` 取自 [−4,4)。`--trig` 对入选的 896 项要求标量与数组都匹配定向 MPFR 的舍入结果。

`--edges` 固定检查 57 项。用级数的首个修正项构造七个函数各三个相邻输入，核对真值到最近中点的距离小于 2⁻⁴⁰ 个浮点间距。另有 36 个 `atan2` 极小比值用例，覆盖次正规中点两侧。该模式同样要求逐项匹配，忽略随机搜索参数。

`--origin` 对七个双精度三角和反三角函数逐项检查 224,066 个输入。它用高精度近似定位零点附近的舍入切换位置，再取两侧邻点、正负值和分段边界。`atan` 单独覆盖 1/128 到 1/64，并检查因 `1 + |x|` 舍入而提前切换的第一个表格边界。`atan2` 还包含跨指数的精确二进制比值以及分母向两侧扰动一个浮点间距的情形。候选位置只用于选样，参考值由有向舍入的 MPFR 独立计算。`verify full` 分别在默认分派和关闭 FMA 时运行这组检查。

`--power --samples 131072 --keep 128 --seed 1747` 从八个指数、对数和幂函数各自的候选集中选取 128 个靠近舍入中点的输入。底数覆盖 1 两侧，指数包含普通、极小和接近上下溢的值。`--power-edges` 固定检查 129 项，包含正负底数、整数与分数指数、精确中点、溢出、下溢和相邻的可表示输入。两个模式都要求标量与数组逐项匹配参考值。

每个保留项都单独用 [MPFR 的向下和向上舍入](https://www.mpfr.org/mpfr-current/mpfr.html#Rounding) 计算上下界，再将两端按目标 IEEE 格式舍入到最近值，中点取偶数。如果不一致，就从 64 位工作精度开始逐次翻倍，最多 4096 位，仍无法判定则报错。结果区分正负零，NaN 按类别判断。`retries` 记录需要提高 MPFR 精度的输入数，与 C++ 内核二次计算的次数无关。

程序逐项比较 Radix 标量、标准库与 Radix 数组，分别报告偏离参考值的项数。Radix 的有限结果偏差超过 1 ULP、特殊值错误或标量与数组不一致都会报错。历史误差样本在 [回归测试](../accuracy/test_check.py) 中另行要求逐位匹配。

## 半整数舍入

[`radix_check_round`](../accuracy/check_round.cpp) 用整数位运算独立计算 `round` 的参考值，检查自动分派、AVX2 上限和标量三种设置。处理器不支持的指令集自动降级。正负零逐位比较，NaN 按类别比较。完整验证命令 `python -m accuracy.verify full` 默认以 1,009 为步长抽查单精度，另测 262,144 个双精度输入。

单独运行 `build/native/benchmarks/Release/radix_check_round.exe --full` 可遍历所有 2³² 种单精度位模式，并对 33,554,432 个双精度输入做同样检查。双精度样本中四分之一使用随机位模式，其余分布在半整数和两侧的相邻浮点数上。

## 单精度小区间与输出复用

`python -m accuracy.single --native <原生对照程序> --samples 16384` 穷举 1 附近三个对数入口的 FP32 输入，补充零附近的样本、正负零、次正规数和各切换点的相邻值。每个输入都用 MPFR 向下和向上舍入核对标量及数组。可加 `--baseline <旧版程序>` 统计相对旧标量结果的位变化。`python -m accuracy.bounds` 另行核对误差预算。

[预分配输出测试](../tests/python/test_outputs.py)覆盖所有逐元素接口、输出对象身份、形状、广播和重叠。`accuracy.check` 的 `multiply_add` 参考值使用目标 IEEE 格式逐步舍入乘法和加法。跨版本 `--eval` 二进制协议仍只传递一元和二元运算。

## 多维 Core 与跨版本对照

[原生测试](../tests/cpp/test_array.cpp)覆盖标量、空维度、带符号步长、地址范围溢出、别名、分配器、工作区、复数表达式、异常传播和嵌套调度。[Python 测试](../tests/python/test_core_arrays.py)覆盖全部逐元素运算的广播、转置、反向输入、带间隔输出与并发调用。

[`benchmarks.core_compare`](../benchmarks/core_compare.py) 要求基线目录内含独立的 `radix/` 包及其编译扩展。候选版本取当前环境安装包。工作进程交替运行，同一时刻只计时一个实现，计时前比较形状、结果与跨版本摘要。执行参数、适用范围与历史对照数据见 [dev15 报告](performance-dev15.md)。

指定 `--layouts tensor --check-precision` 时，两个进程都在计时外用 256 位 MPC 重新计算复数除法、平方根、指数、正余弦、对数、模和相位。先舍入到目标格式，再逐分量比较原始位模式。实矩阵按行求二范数时，基准输入都能精确表示成整数乘以 2⁻⁵⁵，用整数计算平方和，由 MPFR 在目标精度下开方。仅当候选实现的所有分量都匹配参考值时，这九项才允许与旧版有差异。`precision` 字段记录两版偏差数。其他项目和未加该选项的比较仍要求两版摘要相同。

## 与标准库对比

用 [benchmarks.standard](../benchmarks/standard.py) 重复测量 C++ 函数。以下命令适用于 Windows 多配置构建，单配置构建时去掉 `Release/` 和 `.exe`。

```powershell
$env:RADIX_NUM_THREADS = "1"
$exe = "build/native/benchmarks/Release/radix_compare.exe"
python -m benchmarks.standard --native $exe --profiles full random extended loops reuse --rounds 5 --out build/reports/standard
```

每个模式、每轮各保留一份原始 CSV。`summary.csv` 中的 `std_over_radix` 先求同轮标准库与 Radix 的每元素耗时比，再取各轮中位数。大于 1 表示 Radix 较快，`min_ratio` 和 `max_ratio` 给出各轮范围。`full` 为历史的 16 位小数输入，`random` 用 24 位和 53 位均匀分数生成相同分布的输入。`extended` 另测 15 个函数。各模式的输入都在计时前准备。

[Python 标量基准](../benchmarks/scalars.py)可用 `python -m benchmarks.scalars --csv build/reports/scalars.csv` 运行。每个运算用 4,096 个不同的 Python 浮点输入，预热后交替计时 11 轮。四则运算直接写成表达式，其他项使用内置函数或 `math`。`round` 的两种舍入规则在半整数处可能不同，样本中若出现半整数，脚本会提示更换种子。`floor`、`ceil`、`trunc` 和 `round` 的 Python 参考结果是整数，Radix 返回浮点数。`different` 记录两者数值不同的次数，判断误差要看独立的 MPFR 结果。`python_over_radix` 大于 1 表示 Radix 较快。缺少 `math.cbrt` 或 `math.exp2` 的解释器自动略过对应项目。

`python -m benchmarks.dense --strides --csv build/reports/strides.csv` 比较单位步长、倒序、间隔取样和零步长广播。把 `--strides` 换成 `--inplace` 可检查第一项输入复用为输出的耗时。计时前逐行还原输入，每轮只处理一次各行，避免反复求指数和对数改变定义域。

用 `python -m benchmarks.dense --structured --matrices 16 32 64 128 256 512 --csv build/reports/structured.csv` 比较外积、左右对角缩放和加权行列置换。各输入都以完整数组传入，检测矩阵结构的时间计入结果。普通的 `matmul` 另测相互独立的稠密随机矩阵。

用 `python -m benchmarks.dense --matrix-layouts --matrices 32 128 512 1024 --csv build/reports/matrix-layouts.csv` 比较左右转置、双侧转置、反向切片、行列 Gram 矩阵及长窄乘积。长窄用例的内维是 `8n+1`，输出为 `5×min(n,129)` 或它的转置，其他矩阵的边长为 `n`，切片取隔项时内维为 `ceil(n/2)`。输入布局在计时前准备，内核自行打包的时间计入结果。

[当前复测](performance.md)分别给出 C++ 标量、原生连续数组、Python 与 NumPy 的比较结果。扩展函数用 `radix_compare --extended`。[原生归约基准](../benchmarks/reductions.cpp)用 `radix_reductions` 比较求和、均值、点积和二范数，输出两种标准库算法及 Radix 的时间中位数和数值。可用 `--bits 64 --ops sum mean dot norm --sizes 8 31 32 63 4095 4096` 单独比较向量尾部，或用 `--positive` 检查全为正数的输入。`python -m benchmarks.dense --help` 列出普通数组、页面偏移、复数与正交分解的计时参数。`--graphs` 比较已绑定的 CPU 表达式计划与相同输入的 NumPy 表达式，计时包含每次执行时的元数据检查，不含首次建图。普通项计入结果分配与释放。名称以 `_out` 结尾的项目让双方复用各自的结果数组，NumPy 也可复用中间数组。

`radix_compare --loops` 测静态可知函数名的标量循环，`--reuse` 测预分配数组，两者都与写入已有缓冲区的 C++ 标准库循环配对。`--small32` 专测 9 个单精度小区间。`--costs` 单独输出每次调用的纳秒数，包含分配释放、清零分配、查询分派、拥有或复用输出，以及两趟和一趟乘加。分配时间包括线程缓存命中，分派时间包括查询调用和计时循环开销。各部分耗时不可直接相加。

`python -m benchmarks.compare --native <原生对照程序> --json build/reports/compare.json` 在同一进程内成对测量 C++ 入口，再对相同的精度样本分别求出 Radix 标量、标准库和 Radix 数组结果。附加 `--stress --seed 728 --samples 32000` 可对比压力样本，计时仍使用普通有限输入。`--quick` 仅缩短计时。报告的 `backend` 和 `fma` 记录最高可用后端和 FMA 状态。逐项内核见 `--costs` 或 `core.kernel_for`。具体构建方式和结果解读见 [dev8 报告](history/comparison-multiword.md)。

`radix_compare --elementary` 仅测双精度的 16 个初等函数。`radix_compare --entry` 只测 9 个有短路径的标量入口。除 `pow(x, 1)` 外，测试输入按 2⁻⁸⁰ 缩小，函数能在少量判断后返回。这项测量包括驱动的间接调用、实参读取、分派、内核判断和结果写入，不单独计量某条指令。

单独运行 `radix_compare --chain` 可测量 16 个双精度初等函数的连续依赖调用，结果为 CSV。每次用上一个输出乘以 2⁻¹⁰⁰ 再加到下一项输入。输入为零时预先换成 2⁻¹⁵。开始计时前，两端都验证该扰动舍入后不会改变任何输入。每个链长 4,096，每批重复多条链。耗时包括这对额外的乘加与函数调用，适合比较同一测试下的相对变化。

`radix_compare --near` 单独测量 12 个函数的双精度标量调用。对数和幂的底数在 1 附近，`log1p` 与其他函数的自变量在 0 附近，偏移量的绝对值小于 2⁻⁸。`pow` 的指数仍逐项变化。该模式用于观察快速路径，结果不能代替常规输入计时。

`radix_compare --large` 单独测量 `sin`、`cos`、`tan` 的双精度标量调用。每组 4,096 个符号随机的角度，有效数在 (1,2)，一半指数在 12 到 19，另一半在 20 到 1023。两类输入分别测试二次归约和定点归约。

`radix_compare --midpoint` 只测 `--edges` 的 21 个相邻输入。每个函数用三个值反复调用标量接口，可观察极难舍入时高精度计算的代价。该模式不代表常规输入的平均耗时。

`python -m accuracy.compare_polynomials` 在 4,097 个均匀网格点上比较同次数 Taylor 与 Remez 的逼近误差，最后两列分别给出直接舍入和优化后的双精度系数在乘回三次因子后的误差。

### 版本间交替计时

[批次控制程序](../benchmarks/interleave.py) 让不同构建在同一处测试轮流执行，每次只运行一个构建的一批计时。程序使用管道同步，在不同进程间传递的令牌、校准和 CSV 输出都不占用计时区间。每批结束后翻转顺序，每轮也翻转最先运行的顺序。一次完整运行的参数、测量代码和输入都应相同，因此对照的旧静态库也需要配套头文件，并且用新版 `benchmarks/compare.cpp` 重新编译驱动。

可用[配对构建工程](../benchmarks/paired/CMakeLists.txt)对比当前源码与另一个源码目录。下面以已经检出的 `../Radix-before` 为例。两边都使用当前目录的驱动，各自编译头文件和库。这个工程只要求共有的 26 个算术和初等函数、输出复用接口及 FMA 查询。用新的输出目录，避免混入先前的轮次。

```powershell
$env:RADIX_NUM_THREADS = "1"
cmake -S benchmarks/paired -B build/before "-DRADIX_SOURCE:PATH=$((Resolve-Path ../Radix-before).Path)" -DCMAKE_BUILD_TYPE=Release
cmake -S benchmarks/paired -B build/after -DCMAKE_BUILD_TYPE=Release
cmake --build build/before --config Release --target radix_compare
cmake --build build/after --config Release --target radix_compare
python -m accuracy.changes --before build/before/Release/radix_compare.exe --after build/after/Release/radix_compare.exe --samples 65536 --json build/reports/changes.json
foreach ($mode in "full", "random") {
    python -m benchmarks.interleave build/before/Release/radix_compare.exe build/after/Release/radix_compare.exe --mode $mode --rounds 5 --out build/reports/paired
    python -m benchmarks.regression build/reports/paired --mode $mode --out "build/reports/paired/$mode.csv"
}
```

[跨版本精度检查](../accuracy/changes.py)在一元和二元运算中复用相同的输入，比较原生标量与数组的位模式。正负零分别统计，NaN 忽略载荷。正常样本、压力样本和固定边界分别计数。`changed` 对每个改动的输入只计一次。任一结果变化时，新版标量和数组必须都与 MPFR 一致，否则计入 `changed_inexact` 并返回失败。即使两版输出相同，新版标量和数组不一致也会失败。两版共同存在的错误需要另用完整精度检查发现。

输出文件名中依次为从零开始的构建序号、测试模式和轮次。默认是 `full`。两边都支持对应选项时，可用 `--mode` 选择 `random`、`loops`、`reuse`、`entry`、`chain`、`near`、`large`、`midpoint`、`elementary` 或 `quick`。最后一种仅检查流程。

版本间回归报告采用**耗时比**。`vs_before` 是候选版本除以基线的逐轮耗时比中位数，`vs_std` 使用同轮的标准库时间作分母。小于 1 表示候选更快。`vs_min` 使用每轮最快一批，`std_control` 反映相同标准库循环的波动。汇总对各函数等权使用几何平均。两边标准库用时也有明显差异时，应复测再判断。

### dev13 标量和数组对照

[浮点运算对照](performance-dev13.md)分别列出 26 个运算的标量吞吐、数组吞吐和 16 个双精度初等函数的依赖链结果。用各自源码编译 dev12 和 dev13 的 `radix_compare`，再用同一个 Python 环境运行以下命令。将两个可执行文件路径换成相应的构建产物。

```powershell
python -m benchmarks.interleave build/dev13/compare-base.exe build/native/benchmarks/Release/radix_compare.exe --rounds 6 --out build/dev13/final
python -m benchmarks.interleave build/dev13/compare-base.exe build/native/benchmarks/Release/radix_compare.exe --mode chain --rounds 3 --out build/dev13/final
python -m accuracy.bounds
python -m pytest -q tests/python/test_arithmetic.py tests/python/test_elementary.py accuracy/test_check.py
```

两版每个项目交替运行 9 批，每轮分别取中位数。逐轮计算参照时间除以 Radix 时间，再取各轮中位数。若某项速度比在各轮中跨过 1，需结合每轮数据判断。标量调用与数组分开统计，依赖链只统计双精度。重新测量前先结束编译和其他基准任务。

### dev12 跨版本对照

[整库实测](performance-dev12.md)给出四版同机数据。原生逐元素可依次传入 dev9、dev10、dev11 和 dev12 的 `radix_compare`。线性代数使用 [linalg_compare](../benchmarks/linalg_compare.py) 的 `--older`、`--prior`、`--baseline`、`--current` 分别加载这四版桥接库，前两项可选。长内积还可通过 `--previous-python` 指向解包的 dev11 wheel。相同测量设置、不同种子的 JSON 可交给 [linalg_summary](../benchmarks/linalg_summary.py) 配对汇总。单独比较线程波动时用 [linalg_stability](../benchmarks/linalg_stability.py)，两版使用相同的迭代次数。本轮 2,048 阶测试每种子 8 个配对块，其余为 12 个。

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

## dev20 执行路径验证

[原生测试](../tests/cpp/test_devices.cpp)检查寄存器类型、非法引用、视图范围和四种设备语言的入口。[Python 测试](../tests/python/graphs/test_registers.py)遍历公开支持的实数及复数运算，执行小批量多输出图，验证有符号步长、重叠、独立舍入点、精度复核和 CUDA 两条路径。可分别配置 `RADIX_CUDA_STATIC=ON` 和 `OFF` 后运行同一组测试。运行记录见 [dev20](dev20.md)。

## dev19 运算和设备验证

[接口回归](../tests/python/graphs/test_operations.py)覆盖乘后加、延迟复数运算、极大值、布尔掩码、类型转换、非连续输出、驻留数组与归约。设备参数按当前可用的驱动入口展开。`gpu.backend_status()` 可以区分未构建和没有发现可用设备的后端。

```sh
python -m pytest -q tests/python/graphs/test_operations.py accuracy/test_extended.py
python -m accuracy.extended --samples 1024 --csv build/dev19/extended.csv
python -m accuracy.tensor --csv build/dev19/tensor.csv
```

[新增函数检查](../accuracy/test_extended.py)使用独立的实数 MPFR 和复数 MPC 参考。逐设备脚本按函数输出误差，复数按整体差值归一化。实测范围和指标定义见 [dev19 验证记录](dev19.md#本机验证)。

## dev18 设备与分派验证

先保存带独立扩展的 dev17 包，再安装 dev18。在同一 Python 环境下分进程测量。下面用 `build/dev17/compare/live17` 表示包含旧版 `radix/` 的目录。

```sh
python -m benchmarks.dispatch --package build/dev17/compare/live17 --csv build/dispatch-17.csv
python -m benchmarks.dispatch --csv build/dispatch-18.csv
python -m benchmarks.device_pool --csv build/pool-18.csv
python -m benchmarks.core_compare --baseline build/dev17/compare/live17 --json build/interleaved.json --threads 1 --rounds 9
python -m pytest -q tests/python/test_devices.py tests/python/test_outputs.py
```

`dispatch` 对标量、1/16/64 元素数组以及预分配结果计时。每组保留逐轮耗时和循环次数。`core_compare` 轮换两个独立进程和 NumPy，核对返回值摘要。设备测试覆盖共享分配的最后一个引用、跨线程归还、缓存上限和关闭缓存，还检查矩阵边缘块、舍入中点、极小乘积与跨组消去。具体实验条件见[本版对照](performance-dev18.md)。

- `ctest --test-dir build/native -C Release -R "radix[.](devices|backend|tensor)" --output-on-failure` 检查受支持的 SIMD 路由、分块上限、跨类型舍入及模板表达式在各设备上的执行。
- `python -m pytest -v tests/python/test_devices.py tests/python/test_gpu.py` 枚举本机设备，执行实数与复数、跨精度、矩阵、广播、空输入和异常样例。用 `gpu.devices()` 确认本次运行包含哪些后端。
- `python -m accuracy.tensor --csv build/accuracy-tensor.csv` 对同一批输入使用 4352 位 MPFR 参照，分别记录后端、计算精度及不一致的分量数。此项覆盖求和、矩阵和点积，不对 GPU 超越函数作正确舍入保证。
- [后端清单与验证范围](backends.md)列出独立的构建开关和设备限制。无 GPU 构建可同时关闭 `RADIX_ENABLE_OPENCL`、`RADIX_ENABLE_CUDA`、`RADIX_ENABLE_HIP` 和 `RADIX_ENABLE_METAL`。

## dev16 表达式、归约和 GPU

[原生测试](../tests/cpp/test_tensor.cpp)验证 C++ 表达式、视图寿命约束、轴规范化、自定义折叠和复数内积。[Python 测试](../tests/python/test_tensor.py)检查 14 种格式的两两提升、类型转换、分步舍入、空维度、带步长的输出和线程一致性。[设备测试](../tests/python/test_gpu.py)按本机可用的 GPU 驱动和精度参数化。未发现设备时跳过设备计算，仍检查非法设备选择。

在已安装当前候选包的环境中运行以下命令。基线目录应含 dev15 的独立包与扩展。GPU 测量在计时前编译内核、校验结果，计时区间包含显式同步或主机读取。详见 [dev16 报告](performance-dev16.md)。

```sh
python -m pytest -q tests/python/test_tensor.py tests/python/test_gpu.py
python -m benchmarks.core_compare --baseline build/dev16/baseline --layouts tensor --rounds 11 --milliseconds 1.5 --threads 8 --json build/tensor-8.json
python -m benchmarks.tensor_compare --rounds 21 --csv build/gpu.csv
python -m accuracy.tensor --csv build/accuracy-tensor.csv
```

`accuracy.tensor` 用 MPFR 的 4352 位中间精度计算实部和虚部的乘积和，最后按目标 IEEE 754 格式舍入。设备只运行支持的按轴求和项目。要复测先前慢于基线超过 10% 的组合，请沿用原来的 `--threads`、`--layouts` 和 `--baseline`，增加 `--retest build/tensor-8.json` 并指定新的 `--json` 输出文件。需要只测某个操作时还可附加 `--ops multiply_add`。

### 独立检查标量循环

[inline_probe.cpp](../benchmarks/inline_probe.cpp) 分离了 `abs` 和 `subtract` 三个直接循环。用同一个 MSVC x64 开发者 PowerShell，在两个安装目录各编译一次，移除 `dumpbin` 添加的文件名后比较指令。该步骤独立于计时，不能替代端到端测试。

```powershell
foreach ($version in "dev15", "dev16") {
    cl.exe /nologo /std:c++20 /c /O2 /fp:precise /EHsc /MD "/Ibuild/$version/sdk/include" "/Fobuild/$version.obj" benchmarks/inline_probe.cpp
    dumpbin.exe /nologo /disasm "build/$version.obj" | Select-Object -Skip 2 | Set-Content -Encoding utf8 "build/$version.disasm"
}
Compare-Object (Get-Content build/dev15.disasm) (Get-Content build/dev16.disasm) -SyncWindow 0
```
