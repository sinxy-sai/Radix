#include <radix/core/execution.hpp>
#include <radix/core/backend.hpp>
#include <bit>

namespace radix::execution {

Schedule Context::schedule(std::size_t elements, std::size_t tasks, std::size_t bytes, Work work) const noexcept {
    const auto& hw = backend::cpu_info();
    bytes = std::max<std::size_t>(bytes, 1);
    const auto l1 = hw.l1_data_bytes ? hw.l1_data_bytes : 32768;
    const auto l2 = hw.l2_bytes ? hw.l2_bytes : 524288;
    const auto tile = std::bit_floor(std::clamp<std::size_t>(l1 / 2 / bytes, 16, 8192));
    // Leave half the private cache for other streams. Compute-heavy jobs
    // amortize dispatch sooner. Explicit caller grain always takes precedence.
    const auto budget = l2 / (work == Work::streaming ? 2 : work == Work::arithmetic ? 8 : 16);
    const auto chunk = grain ? grain : std::clamp<std::size_t>(budget / bytes, 2048, 65536);
    if (!tasks || !elements) return {0, chunk, tile};
    if (threads == 1 || tasks == 1 || elements <= chunk) return {1, chunk, tile};
    auto cap = thread_limit();
    if (threads) cap = std::min(cap, threads);
    else if (hw.physical_cores) cap = std::min<std::size_t>(cap, hw.physical_cores);
    if (!grain && !threads && work == Work::streaming && hw.l3_bytes &&
        elements < hw.l3_bytes / bytes / 4) cap = std::min<std::size_t>(cap, 4);
    return {std::min({tasks, cap, 1 + (elements - 1) / chunk}), chunk, tile};
}

std::size_t Context::participants(std::size_t elements, std::size_t tasks) const noexcept {
    if (!tasks || !elements) return 0;
    if (tasks == 1 || threads == 1 || elements <= grain) return 1;
    if (!grain) return schedule(elements, tasks, 16).workers;
    const auto limit = threads ? std::min(threads, thread_limit()) : thread_limit();
    return std::min({tasks, limit, 1 + (elements - 1) / grain});
}

}  // namespace radix::execution
