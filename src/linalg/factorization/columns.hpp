#pragma once

#include <radix/core/execution.hpp>

namespace radix::linalg::detail {

// A complete right-hand side stays on a single worker through all
// triangular panels. Splitting the rows would need a barrier at each one.
template <class Fn> void column_blocks(std::size_t rows, std::size_t cols, const Fn& run) {
    if (cols < 64 || rows < 64 || execution::thread_limit() == 1) return run(0, cols);
    const std::size_t tile = cols < 384 ? 32 : 64;
    const auto blocks = (cols + tile - 1) / tile;
    constexpr std::size_t budget = 262144;
    const auto workers = rows >= 512 ? blocks : cols / (budget / (rows * rows));
    if (workers < 2) return run(0, cols);
    execution::parallel_for(blocks, workers, [&](std::size_t b) {
        const auto first = b * tile;
        run(first, std::min(tile, cols - first));
    });
}

} // namespace radix::linalg::detail
