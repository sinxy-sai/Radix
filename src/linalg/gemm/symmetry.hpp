#pragma once

#include "operand.hpp"

#include "gemm.hpp"
#include <radix/core/execution.hpp>
#include <radix/core/matrix.hpp>
#include <algorithm>

namespace radix::linalg::detail::simd {

// Equal addresses and transposed strides prove the relationship without
// a scan. Otherwise compare every distinct pair, including the tail slab.
// Packing still validates the range and finiteness of both operands.
template <Real T> bool transposes(const Operand<T>& a, const Operand<T>& b) noexcept {
    if (a.rows() != b.cols() || a.rows() < 32 || a.cols() < 16) return false;
    if (a.origin == b.origin && a.row_step == b.col_step && a.col_step == b.row_step) return true;
    const bool square =
        a.origin == b.origin && a.rows() == a.cols() && a.row_step == b.row_step && a.col_step == b.col_step;
    constexpr std::size_t block = 32;
    for (std::size_t start = 0; start < a.cols(); start += block) {
        const auto end = std::min(a.cols(), start + block);
        for (std::size_t i = square ? start : 0; i < a.rows(); ++i) {
            const auto limit = square ? std::min(end, i) : end;
            for (std::size_t j = start; j < limit; ++j)
                if (a(i, j) != b(j, i)) return false;
        }
    }
    return true;
}

// For a diagonal tile, end each partial group on a packed panel boundary.
// The remaining rectangle is still one regular microkernel invocation.
template <class Emit>
void upper_panels(std::size_t row, std::size_t col, std::size_t rows, std::size_t cols, Emit emit) {
    if (row >= col + cols) return;
    std::size_t start = 0;
    while (start < cols && col + start + panel_cols < row + rows) {
        const auto width = std::min(cols - start, panel_cols);
        if (col + start + width > row) emit(start, col + start + width - row, width);
        start += width;
    }
    if (start < cols) emit(start, rows, cols - start);
}

// All packing and compute tasks have finished. Read only the strict upper
// triangle and assign disjoint destination rows to workers.
template <Real T> void reflect_upper(std::span<T> dst, std::size_t n) {
    constexpr std::size_t block = 32;
    execution::parallel_for((n + block - 1) / block, dst.size() / 65536, [&](std::size_t t) {
        const auto first = block * t, end = std::min(n, first + block);
        for (std::size_t j = 0; j < end; j += block) {
            for (auto i = first; i < end; ++i) {
                const auto limit = std::min(i, j + block);
                for (auto k = j; k < limit; ++k) dst[i * n + k] = dst[k * n + i];
            }
        }
    });
}

} // namespace radix::linalg::detail::simd
