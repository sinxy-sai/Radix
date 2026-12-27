#pragma once

#include <radix/core/execution.hpp>
#include <span>

namespace radix::execution::detail {

using BlockTask = void (*)(const void*, std::size_t, std::size_t);
void run_blocks(std::size_t elements, std::size_t bytes, Work work, const void* context, BlockTask task);

// Call only after checking shapes and aliases. A singleton is a read-only
// broadcast input. Exact in-place aliases always cover the same range.
template <class Fn, class... T>
void for_blocks(std::size_t n, Work work, const Fn& kernel, std::span<T>... arrays) {
    if (n < 2048 || thread_limit() == 1) return kernel(arrays...);
    const auto apply = [&](std::size_t first, std::size_t count) {
        const auto slice = [&](auto span) { return span.size() <= 1 ? span : span.subspan(first, count); };
        kernel(slice(arrays)...);
    };
    run_blocks(n, (sizeof(T) + ...), work, &apply, [](const void* p, std::size_t first, std::size_t size) {
        (*static_cast<decltype(apply)*>(p))(first, size);
    });
}

} // namespace radix::execution::detail
