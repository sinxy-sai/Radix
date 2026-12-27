#pragma once

#include "packing.hpp"
#include "registers.hpp"

namespace radix::linalg::detail::simd {
namespace {

template <Real T> Kernel choose_kernel() noexcept {
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) {
        if constexpr (std::same_as<T, float>)
            return single512;
        else
            return double512;
    }
#endif
    return panel_kernel<std::same_as<T, double>>;
}

enum class Mode { fallback, zero, product };
enum class Method { compensated, paired, exact, blocks };

// Chosen exactly once after all packing tasks have published their
// bounds. The policy is immutable while the output tiles are running.
template <Real T> struct ProductPolicy {
    Mode mode = Mode::fallback;
    Guard guard{};
    Kernel regular = choose_kernel<T>(), direct = choose_kernel<float>(), paired = paired_kernel;
    FixedGrid fixed{};
    bool exact_grid{}, exact_blocks{}, exact_parts{}, all_pairs{};
    const double* scales{};

    void prepare(const PackedPanels<T>& p) noexcept {
#ifdef RADIX_HAS_AVX512
        if (backend::use_avx512()) paired = paired512;
#endif
        const auto k = p.k;
        const auto mid = p.peaks.data() + p.row_blocks;
        const auto x = bounds(p.peaks.data(), mid), y = bounds(mid, p.peaks.data() + p.peaks.size());
        const auto lhs = x.magnitude(), rhs = y.magnitude();
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) return;
        if (lhs == 0 || rhs == 0) {
            mode = Mode::zero;
            return;
        }
        if (lhs > 0x1p450 || rhs > 0x1p450 || lhs < 0x1p-450 || rhs < 0x1p-450) return;
        if (p.source == LeftMode::general) {
            // A sample can select the ordinary kernel, never certify it.
            // Both sides were fully scanned. Let wide exponents retry
            // with the usual row/column scaling and grid checks.
            if (lhs >= 16. || rhs >= 16. || lhs < 0.5 || rhs < 0.5) return;
            guard = Guard::blocked(k, std::ilogb(lhs * rhs) + 1);
        } else if (p.eligible) {
            // The measured grid widths need not split the bit budget evenly.
            const int bits = x.grid.bits + y.grid.bits;
            exact_grid = bits <= p.budget;
            exact_blocks = !exact_grid && bits <= 49;
            // Each merge residual is a multiple of 2^-bits. For the
            // paired path the shared products also need 2p and 2q bits.
            // At k <= 2^14 there are < 2^15 residuals, each <= 2^-36
            // (B <= 2^17). On a 2^-72 grid even their absolute sum fits
            // in 51 bits. This includes every intermediate low sum.
            exact_parts = exact_blocks || (x.grid.bits <= 36 && y.grid.bits <= 36);
            if (!exact_grid && !exact_blocks) {
                // A mixed grid can need corrections from either operand.
                for (std::size_t i = 0; i < p.peaks.size(); ++i)
                    if (2 * p.peaks[i].grid.bits <= p.budget) p.correct(i);
            }
            all_pairs = (x.grid.mask & y.grid.mask) != 0;
            if (x.grid.scaled || y.grid.scaled) scales = p.pairs.scales;
            guard = exact_blocks ? Guard::grid_blocks(k, bits)
                                 : Guard::blocked(k, x.grid.headroom + y.grid.headroom);
            if (exact_blocks) {
                // Keep the compensated merge out of the binary32 loop.
                direct = panel_kernel<false, true>;
#ifdef RADIX_HAS_AVX512
                if (backend::use_avx512()) direct = grid512;
#endif
            }
#ifdef RADIX_HAS_VNNI
            if (exact_grid && backend::use_vnni()) fixed = FixedGrid::make(x.grid.bits, y.grid.bits);
            if (fixed.depth) {
                direct = fixed.left_shift ? fixed_left512 : fixed.right_shift ? fixed_right512 : fixed512;
                scales = p.pairs.scales;
            }
#endif
        } else {
            exact_grid = k >= 32 && on_grid(p.left, p.m, k, p.stride, lhs, p.budget / 2) &&
                         on_grid(p.right, 1, p.padded_n * k, 0, rhs, p.budget - p.budget / 2);
            if constexpr (std::same_as<T, double>)
                guard = Guard::blocked(k, std::ilogb(lhs * rhs) + 1);
            else
                guard = Guard::make<T>(lhs * rhs, k, x.row_sum * rhs);
        }
        mode = Mode::product;
    }

    template <class Run> void select(const PackedPanels<T>& p, Tile t, const Run& run) const {
        const auto [row, col, rows, cols] = t;
        if (exact_grid) return run(t, Method::exact);
        if (exact_blocks) return run(t, Method::blocks);
        if (all_pairs) return run(t, Method::paired);
        if (!p.eligible) return run(t, Method::compensated);
        // No global proof. Keep homogeneous tiles whole, splitting only
        // those straddling incompatible panels. A rejected entry affects
        // at most its eight rows or sixteen columns.
        const auto* x = p.peaks.data() + row / 8;
        const auto* y = p.peaks.data() + p.row_blocks + col / panel_cols;
        const auto nx = (rows + 7) / 8, ny = (cols + panel_cols - 1) / panel_cols;
        unsigned left_mask = 0, right_mask = 0;
        for (std::size_t i = 0; i < nx; ++i) left_mask |= x[i].grid.mask;
        for (std::size_t j = 0; j < ny; ++j) right_mask |= y[j].grid.mask;
        if (!(left_mask & right_mask)) {
            run(t, Method::compensated);
            return;
        }
        const auto gx = bounds(x, x + nx).grid, gy = bounds(y, y + ny).grid;
        if (gx.mask & gy.mask) {
            run(t, gx.bits + gy.bits <= p.budget ? Method::exact : Method::paired);
            return;
        }
        for (std::size_t i = 0; i < rows; i += 8) {
            for (std::size_t j = 0; j < cols; j += panel_cols) {
                const auto a_grid = x[i / 8].grid, b_grid = y[j / panel_cols].grid;
                const Tile part{row + i, col + j, std::min<std::size_t>(8, rows - i),
                                std::min(panel_cols, cols - j)};
                if (a_grid.bits + b_grid.bits <= p.budget)
                    run(part, Method::exact);
                else if (a_grid.mask & b_grid.mask)
                    run(part, Method::paired);
                else
                    run(part, Method::compensated);
            }
        }
    }
};

} // namespace
} // namespace radix::linalg::detail::simd
