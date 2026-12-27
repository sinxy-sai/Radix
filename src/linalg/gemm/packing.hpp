#pragma once

#include "operand.hpp"

#include "fixed.hpp"
#include "pairs.hpp"
#include "pack_copy.hpp"
#include "plan.hpp"
#include "core/backend/simd/features.hpp"
#include "core/memory/buffer_access.hpp"
#include "linalg/kernels/dispatch.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace radix::linalg::detail::simd {

// Reuse allocation only. Inputs are always repacked, including when their
// addresses match a previous call. Only one modest scratch area is retained.
struct Workspace {
    Buffer<double> data;
    Buffer<double> factors;
    std::vector<Range> peaks;
    void reserve(std::size_t count, std::size_t tasks) {
        if (data.size() < count) data = memory::detail::BufferAccess::output<double>(count);
        peaks.resize(tasks);
    }
};

// If all entries of a matrix lie on a common power-of-two grid, and
// their integer coefficients fit in 'bits', the product of two such
// matrices can sometimes be accumulated exactly with ordinary FMAs.
// The probe only accepts after checking every entry, excluding padding.
inline bool on_grid(const double* ptr, std::size_t rows, std::size_t cols, std::size_t stride, double peak,
                    int bits) noexcept {
    // Spacing 2^(floor(log2(peak))+1-bits). Adding any entry keeps the
    // biased value in the same binade. Subtracting the bias is exact.
    const double offset = std::scalbn(1.5, std::ilogb(peak) + 53 - bits);
    const auto bias = _mm256_set1_pd(offset);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = ptr + i * stride;
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            const auto x = _mm256_loadu_pd(row + j);
            const auto rounded = _mm256_sub_pd(_mm256_add_pd(x, bias), bias);
            if (_mm256_movemask_pd(_mm256_cmp_pd(x, rounded, _CMP_NEQ_UQ))) return false;
        }
        for (; j < cols; ++j)
            if ((row[j] + offset) - offset != row[j]) return false;
    }
    return true;
}

enum class LeftMode { pack, general, unit };

// Geometry and scratch storage for one slab. Tickets cover all of B
// before the contiguous rows of A, keeping the shorter jobs for last.
// A ticket owns its peak slot and never touches another ticket's data.
template <Real T> struct PackedPanels {
    Operand<T> a, b;
    std::size_t first_row, first_col, m, n;
    LeftMode source;
    std::vector<Range>& peaks;
    double* left;

    const std::size_t k = a.cols();
    const std::size_t padded_m = round_up(m, 8), padded_n = round_up(n, panel_cols);
    const bool borrow = source != LeftMode::pack;
    const std::size_t stride = borrow ? a.row_stride() : round_up(k, 8) + 8;
    const std::size_t row_blocks = padded_m / 8, panels = padded_n / panel_cols;
    double* const right = borrow ? left : left + padded_m * stride;
    const double* input = left;
    const bool eligible =
        source == LeftMode::unit || (!borrow && std::same_as<T, double> && PairFactors::eligible(m, n, k));
    const int budget = 53 - static_cast<int>(std::bit_width(k - 1));
    PairFactors pairs{};

#ifdef RADIX_HAS_AVX512
    const bool avx512 = backend::use_avx512();
    const bool wide = borrow && b.contiguous_rows() && n == padded_n && avx512;
#else
    static constexpr bool wide = false;
#endif
    const bool general = wide && source == LeftMode::general;
    const bool unit = wide && source == LeftMode::unit;
    // Pack adjacent panels on the same row walk. Classify them separately.
    const std::size_t paired_jobs =
        !unit && b.contiguous_rows() && k >= 512 && (n >= 128 || execution::thread_limit() == 1)
            ? n / (2 * panel_cols)
            : 0;
    const std::size_t bundle = panels - paired_jobs;
    // Independent stripes keep workers occupied even with few B panels.
    const std::size_t stripes =
        general && bundle < execution::thread_limit() && k >= 2048 ? std::min<std::size_t>(8, k / 1024) : 1;
    const std::size_t right_jobs = bundle * stripes;
    const std::size_t jobs = row_blocks + right_jobs;

    PackedPanels(const Operand<T>& lhs, const Operand<T>& rhs, std::size_t i, std::size_t j, std::size_t rows,
                 std::size_t cols, Workspace& scratch, LeftMode mode)
        : a(lhs), b(rhs), first_row(i), first_col(j), m(rows), n(cols), source(mode), peaks(scratch.peaks),
          left(scratch.data.data()) {
        peaks.resize(row_blocks + (general ? right_jobs : panels));
        if constexpr (std::same_as<T, double>) {
            if (borrow) input = a.at(first_row);
        }
        if (eligible) pairs = PairFactors::make(scratch.factors.data(), padded_m + padded_n, k);
    }

    void pack(std::size_t ticket) const noexcept {
        if (ticket < right_jobs)
            pack_right(ticket);
        else
            pack_left(ticket - right_jobs);
    }

    // Conversion writes only into this task's input panel. It can
    // start once the global grid has been proved and must finish before
    // any output block reads the new representation.
    void convert(const FixedGrid& fixed, std::size_t t) const noexcept {
        if (t < row_blocks) {
            fixed.rows(left + 8 * t * stride, stride, k, pairs.scales + 8 * t);
        } else {
            const auto j = (t - row_blocks) * panel_cols;
            fixed.columns(right + j * k, k, pairs.scales + padded_m + j);
        }
    }

    void correct(std::size_t index) const noexcept {
        if (index < row_blocks) {
            const auto start = 8 * index;
            for (std::size_t i = start; i < start + 8; ++i) pairs.row(i, input + i * stride, k);
        } else {
            const auto start = (index - row_blocks) * panel_cols;
            pairs.panel(padded_m + start, right + start * k, k);
        }
    }

private:
    void record(std::size_t index, const Peak& peak) const noexcept {
        const bool lhs = index < row_blocks;
        const auto start = lhs ? index * 8 : (index - row_blocks) * panel_cols;
        double* data = lhs ? left + start * stride : right + start * k;
        auto range = peak.range();
        if (eligible) {
            const auto offset = lhs ? start : padded_m + start;
            if (!panel::prepare(data, pairs.scales + offset, k, lhs ? stride : 0, range.lo, range.hi,
                                range.grid)) {
                range.hi = std::numeric_limits<double>::infinity();
            } else if (range.grid.mask && 2 * range.grid.bits > budget) {
                // Coarse panels can skip the corrections if every product
                // is exact. Keep the common high-precision case in this job.
                correct(index);
            }
        }
        peaks[index] = range;
    }

    void pack_right(std::size_t ticket) const noexcept {
        Peak peak;
        const auto job = stripes == 1 ? ticket : ticket % bundle;
        const bool two = job < paired_jobs;
        const auto panel_index = two ? 2 * job : job + paired_jobs;
        const auto start = panel_index * panel_cols;
        auto* p = right + start * k;
        if (!b.contiguous_rows()) {
            const auto width = std::min(panel_cols, n - start);
            if (b.row_step == 1) {
                peak.transpose<false>(p, panel_cols, b.at(0, first_col + start), b.col_step, k, width);
                if (width < panel_cols) {
                    for (std::size_t t = 0; t < k; ++t, p += panel_cols)
                        std::fill(p + width, p + panel_cols, 0.);
                }
            } else {
                for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                    peak.copy<false, true>(p, b.at(t, first_col + start), width, b.col_step);
                    std::fill(p + width, p + panel_cols, 0.);
                }
            }
            record(row_blocks + panel_index, peak);
            return;
        }
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, float>) {
            if (avx512 && n - start >= panel_cols) {
                const auto bound = pack512(p, b.at(0) + first_col + start, b.row_stride(), k, two);
                peaks[row_blocks + panel_index] = {
                    0., std::isfinite(bound) ? bound : std::numeric_limits<double>::infinity()};
                if (two) peaks[row_blocks + panel_index + 1] = peaks[row_blocks + panel_index];
                return;
            }
        }
        if constexpr (std::same_as<T, double>) {
            if (general) {
                const auto stripe = stripes == 1 ? 0 : ticket / bundle;
                const auto first = k * stripe / stripes;
                const auto last = k * (stripe + 1) / stripes;
                const double bound = pack512(p + first * panel_cols, b.at(first) + first_col + start,
                                             b.row_stride(), k, last - first, two);
                peaks[row_blocks + ticket] = {0., bound};
                return;
            }
            if (unit) {
                const auto j = padded_m + start;
                const bool ok = unit512(p, b.at(0) + first_col + start, b.row_stride(), k, pairs.high + j,
                                        pairs.low + j, pairs.guard.bias);
                peaks[row_blocks + ticket] = {
                    0., ok ? 1. : std::numeric_limits<double>::infinity(), {52, PanelGrid::mixed}};
                return;
            }
        }
#endif
        if (two) {
            Peak next;
            for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                const auto* src = b.at(t) + first_col + start;
                peak.copy(p, src, panel_cols);
                next.copy(p + panel_cols * k, src + panel_cols, panel_cols);
            }
            record(row_blocks + panel_index + 1, next);
        } else if (n - start >= panel_cols) {
            for (std::size_t t = 0; t < k; ++t, p += panel_cols)
                peak.copy(p, b.at(t) + first_col + start, panel_cols);
        } else {
            const auto width = std::min(panel_cols, n - start);
            for (std::size_t t = 0; t < k; ++t, p += panel_cols) {
                peak.copy(p, b.at(t) + first_col + start, width);
                std::fill(p + width, p + panel_cols, 0.);
            }
        }
        record(row_blocks + panel_index, peak);
    }

    void pack_left(std::size_t index) const noexcept {
        Peak peak;
        const auto start = index * 8;
        if (a.row_step == 1 && !borrow) {
            const auto h = std::min<std::size_t>(8, m - start);
            peak.transpose<true>(left + start * stride, stride, a.at(first_row + start), a.col_step, h, k);
            for (auto i = start; i < start + 8; ++i) {
                auto* dst = left + i * stride;
                if (i >= m) std::fill_n(dst, k, 0.);
                if (eligible) std::fill(dst + k, dst + round_up(k, 8), 0.);
            }
            record(index, peak);
            return;
        }
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, float>) {
            if (avx512 && a.contiguous_rows() && k % 8 == 0 && m - start >= 8) {
                const auto bound =
                    rows512(left + start * stride, stride, a.at(first_row + start), a.row_stride(), k);
                peaks[index] = {0.,
                                std::isfinite(bound.peak) ? bound.peak
                                                          : std::numeric_limits<double>::infinity(),
                                {},
                                bound.row_sum};
                return;
            }
        }
#endif
        if (source == LeftMode::unit) {
            auto& range = peaks[index];
            range = {0., 1., {52, PanelGrid::mixed}};
            for (std::size_t i = start; i < start + 8; ++i) {
                if (!panel::unit_grid(input + i * stride, k)) {
                    range.hi = std::numeric_limits<double>::infinity();
                    return;
                }
                pairs.scales[i] = 1.;
            }
            correct(index);
            return;
        }
        if (borrow) {
            double bound = 0.;
            for (std::size_t i = start; i < start + 8; ++i) {
                const auto value = maximum(VectorView<T>{a.at(first_row + i), k});
                if (!std::isfinite(value)) {
                    bound = std::numeric_limits<double>::infinity();
                    break;
                }
                bound = std::max(bound, value);
            }
            peaks[index] = {0., bound};
            return;
        }
        for (std::size_t i = start; i < start + 8; ++i) {
            auto* dst = left + i * stride;
            if (i >= m)
                std::fill_n(dst, k, 0.);
            else if (a.col_step == 1)
                peak.copy<true>(dst, a.at(first_row + i), k);
            else
                peak.copy<true, true>(dst, a.at(first_row + i), k, a.col_step);
            if (eligible) std::fill(dst + k, dst + round_up(k, 8), 0.);
        }
        record(index, peak);
    }
};

} // namespace radix::linalg::detail::simd
