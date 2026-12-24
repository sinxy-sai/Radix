# 历次性能与精度报告

这里保存 0.3 和 0.4 开发期的实测记录。版本、输入、编译器及计时口径以各篇正文为准。命令按当时的项目目录编写，复现实验请用对应版本的源码。当前版本见 [0.4.0 验证报告](../release-0.4.0.md)。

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

## 早期基准

- [0.4.0 首轮对比](comparison-0.4.md)
- [0.3.0 基准](comparison.md)
