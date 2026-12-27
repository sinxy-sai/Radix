#pragma once

#include "../kernels/dispatch.hpp"
#include "operand.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace radix::linalg::detail::structured {

// Two nonzero entries already rule out selection along that row or column.
template <class Input> bool candidate(const Input& a, const Input& b) noexcept {
    return a.cols() == 1 || (a.rows() >= 8 && b.cols() >= 8 && a.cols() >= 8 &&
                             (a(0, 0) == 0 || a(0, 1) == 0 || b(0, 0) == 0 || b(1, 0) == 0));
}

template <Real T> struct Scalar {
    static constexpr std::size_t width = 1;
    static bool finite(const T* row) noexcept { return std::isfinite(*row); }
    static unsigned nonzero(const T* row) noexcept { return *row != 0; }
    static void scale(T* dst, T x, const T* row) noexcept { *dst = one_product(x, *row); }
    template <bool Shuffle>
    static void weighted(T* dst, const T* row, const T* weights, const std::int32_t* indices,
                         std::size_t j) noexcept {
        *dst = one_product(row[Shuffle ? static_cast<std::size_t>(indices[j]) : j], weights[j]);
    }
};

template <class Block, Real T> bool all_finite(Operand<T> a) noexcept {
    if (a.row_step == 1 && a.col_step != 1) a = a.transpose();
    if (a.col_step != 1) {
        for (std::size_t i = 0; i < a.rows(); ++i)
            for (std::size_t j = 0; j < a.cols(); ++j)
                if (!std::isfinite(a(i, j))) return false;
        return true;
    }
    const bool flat = a.cols() == a.row_stride();
    const auto width = flat ? a.rows() * a.cols() : a.cols();
    for (std::size_t i = 0; i < (flat ? 1 : a.rows()); ++i) {
        const auto* row = a.at(i);
        std::size_t j = 0;
        for (; j + Block::width <= width; j += Block::width)
            if (!Block::finite(row + j)) return false;
        for (; j < width; ++j)
            if (!std::isfinite(row[j])) return false;
    }
    return true;
}

// Zero denotes an empty row/column. Other entries are one-based offsets
// on the contraction axis. Visit only logical entries, never row padding.
template <bool Columns, class Block, Real T> bool selections(Operand<T> a, std::int32_t* index) noexcept {
    if (a.row_step == 1 && a.col_step != 1) return selections<!Columns, Block>(a.transpose(), index);
    for (std::size_t i = 0; i < a.rows(); ++i) {
        const auto* row = a.at(i);
        auto record = [&](std::size_t j) {
            auto& slot = index[Columns ? j : i];
            if (slot || !std::isfinite(a(i, j))) return false;
            slot = static_cast<std::int32_t>((Columns ? i : j) + 1);
            return true;
        };
        std::size_t j = 0;
        if (a.col_step == 1) {
            for (; j + Block::width <= a.cols(); j += Block::width) {
                auto mask = Block::nonzero(row + j);
                while (mask) {
                    if (!record(j + static_cast<unsigned>(std::countr_zero(mask)))) return false;
                    mask &= mask - 1;
                }
            }
        }
        for (; j < a.cols(); ++j)
            if (a(i, j) != 0 && !record(j)) return false;
    }
    return true;
}

template <class Block, Real T>
void scale_rows(Operand<T> a, Operand<T> b, std::span<T> out, const std::int32_t* indices) {
    const auto n = b.cols();
    execution::parallel_for(a.rows(), out.size() / 65536, [&](std::size_t i) {
        auto* dst = out.data() + i * n;
        if (indices && !indices[i]) {
            std::fill_n(dst, n, T{});
            return;
        }
        const auto p = indices ? static_cast<std::size_t>(indices[i] - 1) : 0;
        const auto scale = a(i, p);
        if (b.col_step != 1) {
            for (std::size_t j = 0; j < n; ++j) dst[j] = one_product(scale, b(p, j));
            return;
        }
        const auto* src = b.at(p);
        std::size_t j = 0;
        for (; j + Block::width <= n; j += Block::width) Block::scale(dst + j, scale, src + j);
        for (; j < n; ++j) dst[j] = one_product(scale, src[j]);
    });
}

template <bool Shuffle, class Block, Real T>
void scale_columns(Operand<T> a, std::span<T> out, const std::int32_t* indices, VectorView<T> weights) {
    const auto n = weights.size();
    execution::parallel_for(a.rows(), out.size() / 65536, [&](std::size_t i) {
        auto* dst = out.data() + i * n;
        if (a.col_step != 1) {
            for (std::size_t j = 0; j < n; ++j)
                dst[j] = one_product(a(i, Shuffle ? static_cast<std::size_t>(indices[j]) : j), weights[j]);
            return;
        }
        const auto* row = a.at(i);
        std::size_t j = 0;
        for (; j + Block::width <= n; j += Block::width)
            Block::template weighted<Shuffle>(dst + j, row, weights.data(), indices, j);
        for (; j < n; ++j) Scalar<T>::template weighted<Shuffle>(dst + j, row, weights.data(), indices, j);
    });
}

// Each output has at most one nonzero term. Before omitting products
// check even the entries multiplied by structural zeros (0*inf is NaN).
template <class Block, Real T> bool product(Operand<T> a, Operand<T> b, std::span<T> out) {
    if (a.cols() == 1) {
        scale_rows<Block>(a, b, out, nullptr);
        return true;
    }
    if (a.cols() > std::numeric_limits<std::int32_t>::max()) return false;
    if (a(0, 0) == 0 || a(0, 1) == 0) {
        Buffer<std::int32_t> indices(a.rows());
        if (selections<false, Block>(a, indices.data())) {
            if (!all_finite<Block>(b)) return false;
            scale_rows<Block>(a, b, out, indices.data());
            return true;
        }
    }
    if (b(0, 0) != 0 && b(1, 0) != 0) return false;
    Buffer<std::int32_t> indices(b.cols());
    if (!selections<true, Block>(b, indices.data()) || !all_finite<Block>(a)) return false;
    Buffer<T> weights(b.cols());
    bool diagonal = b.cols() <= b.rows();
    for (std::size_t j = 0; j < b.cols(); ++j) {
        if (!indices[j]) continue;
        const auto p = static_cast<std::size_t>(--indices[j]);
        diagonal &= p == j;
        weights[j] = b(p, j);
    }
    auto scale = diagonal ? scale_columns<false, Block, T> : scale_columns<true, Block, T>;
    scale(a, out, indices.data(), weights.span());
    return true;
}

#ifdef RADIX_HAS_FMA
template <Real T> bool product256(Operand<T>, Operand<T>, std::span<T>);
#endif

} // namespace radix::linalg::detail::structured
