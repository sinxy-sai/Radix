#include <radix/core/execution.hpp>

namespace radix::execution {

std::size_t Context::participants(std::size_t elements, std::size_t tasks) const noexcept {
    if (!tasks || !elements) return 0;
    if (tasks == 1 || threads == 1 || elements <= grain) return 1;
    const auto maximum = threads ? std::min(threads, thread_limit()) : thread_limit();
    return std::min({tasks, maximum, 1 + (elements - 1) / std::max<std::size_t>(1, grain)});
}

}  // namespace radix::execution
