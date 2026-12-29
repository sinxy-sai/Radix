#define RADIX_SIMD_512
#include "operand.hpp"
#include "pack_copy.hpp"

#include "registers.hpp"
#include "guard.hpp"
#include "grid.hpp"
#include "linalg/kernels/rounding.hpp"
#include "linalg/kernels/dispatch.hpp"
#include <utility>

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// Read a whole regular rectangle in one pass where possible. Compare
// unsigned representations to keep infinities and NaNs at the maximum.
template <Real T> double peak_direct(const Operand<T>& a) noexcept {
    const auto m = a.row_stride() == a.cols() ? std::size_t{1} : a.rows();
    const auto n = m == 1 ? a.cols() * a.rows() : a.cols();
    auto peak = _mm512_setzero_si512();
    for (std::size_t i = 0; i < m; ++i) {
        auto* row = a.at(i);
        std::size_t j = 0;
        for (; j + lanes <= n; j += lanes)
            peak = _mm512_max_epu64(peak, _mm512_castpd_si512(absolute(unaligned(row + j))));
        for (; j < n; ++j) peak = _mm512_max_epu64(peak, _mm512_castpd_si512(absolute(splat(row[j]))));
    }
    return std::bit_cast<double>(_mm512_reduce_max_epu64(peak));
}

template <Real T>
RADIX_COLD void revisit(const Operand<T>& a, const Operand<T>& b, T* out, std::size_t i, std::size_t j,
                        unsigned mask, std::size_t pitch) {
    do {
        const auto l = j + std::countr_zero(mask);
        out[i * pitch + l] =
            products<T>(a.cols(), [&](std::size_t k) { return std::pair{a(i, k), b(k, l)}; });
        mask &= mask - 1;
    } while (mask);
}

template <bool Two, bool Exact, Real T, std::size_t... I>
RADIX_KERNEL_INLINE void direct_rows(const Operand<T>& a, const Operand<T>& b, T* out, std::size_t pitch,
                                     const double* left, std::size_t stride, std::size_t row, std::size_t col,
                                     Guard g, std::index_sequence<I...>) {
    constexpr bool compensate = std::same_as<T, double> && !Exact;
    const auto bias = splat(g.bias), radius = splat(g.bound);
    Row<compensate> rows[sizeof...(I)];
    for (auto& r : rows) {
        r.h0 = r.h1 = bias;
        r.l0 = r.l1 = splat(0.);
    }
    const auto depth = a.cols();
    for (std::size_t k = 0, off = col; k != depth; ++k, off += b.row_stride()) {
        const auto* right = b.origin + off;
        const V u = unaligned(right), v = Two ? unaligned(right + lanes) : splat(0.);
        (rows[I].step(splat(left[I * stride + k]), u, v), ...);
    }
    const auto commit = [&](V high, [[maybe_unused]] V low, T* dst) {
        if constexpr (compensate)
            return merge_interval(minus(high, bias), low, radius, dst);
        else if constexpr (std::same_as<T, float>)
            return narrow_interval(high, radius, dst);
        else {
            write_unaligned(dst, high);
            return 0u;
        }
    };
    for (std::size_t i = 0; i < sizeof...(I); ++i) {
        auto* dest = out + (row + i) * pitch + col;
        unsigned mask = commit(rows[i].h0, rows[i].l0, dest);
        if constexpr (Two) mask |= commit(rows[i].h1, rows[i].l1, dest + lanes) << lanes;
        if (mask) revisit(a, b, out, row + i, col, mask, pitch);
    }
}

template <bool Exact, Real T>
RADIX_KERNEL_INLINE void strip(const Operand<T>& a, const Operand<T>& b, T* out, std::size_t pitch,
                               const double* left, std::size_t stride, std::size_t i, bool symmetric,
                               Guard g) {
    constexpr auto group = std::same_as<T, double> ? 4 : 8;
    const auto rows = std::make_index_sequence<group>{};
    std::size_t j = symmetric ? i / lanes * lanes : 0;
    for (; j + 2 * lanes <= b.cols(); j += 2 * lanes)
        direct_rows<true, Exact>(a, b, out, pitch, left, stride, i, j, g, rows);
    if (j < b.cols()) direct_rows<false, Exact>(a, b, out, pitch, left, stride, i, j, g, rows);
}

// If the two integer coefficient widths plus ceil(log2(k)) fit
// in 53 bits, all partial sums are exact in binary64.
template <Real T> bool fits(const Operand<T>& a, double peak, int bits) noexcept {
    return on_grid(a.origin, a.rows(), a.cols(), a.row_stride(), peak, bits);
}

bool doubles(const Operand<double>& a, const Operand<double>& b, double* dst, std::size_t pitch,
             bool symmetric, double x, double y, int bits) {
    if (!(y >= 0x1p-450 && y <= 0x1p450)) return false;
    if (bits && fits(b, y, bits)) {
        for (std::size_t i = 0; i < a.rows(); i += 4)
            strip<true>(a, b, dst, pitch, a.at(i), a.row_stride(), i, symmetric, {});
    } else {
        const auto guard = Guard::make<double>(x * y, a.cols());
        for (std::size_t i = 0; i < a.rows(); i += 4)
            strip<false>(a, b, dst, pitch, a.at(i), a.row_stride(), i, symmetric, guard);
    }
    return true;
}

// Transpose only the sixteen columns about to be used. Clip the
// final row of a symmetric product to the end of this panel.
bool transposed(const Operand<double>& a, const Operand<double>& b, double* out, bool symmetric, double x,
                int bits) {
    alignas(64) double storage[128 * panel_cols];
    const auto k = a.cols(), n = b.cols();
    for (std::size_t j = 0; j < n; j += panel_cols) {
        const auto count = std::min(panel_cols, n - j);
        Peak p;
        p.transpose<false>(storage, panel_cols, b.at(0, j), b.col_step, k, count);
        auto left = a;
        if (symmetric) left.height = j + count;
        const Operand<double> right(MatrixView<double>({storage, k * panel_cols}, k, count, panel_cols));
        if (!doubles(left, right, out + j, n, false, x, p.range().magnitude(), bits)) return false;
    }
    return true;
}

} // namespace

template <Real T> bool direct512(const Operand<T>& a, const Operand<T>& b, T* out, bool symmetric) {
    const auto k = a.cols();
    const int budget = 53 - static_cast<int>(std::bit_width(k - 1));
    if constexpr (std::same_as<T, double>) {
        if (a.rows() % 4 || (!b.contiguous_rows() && b.row_step != 1)) return false;
        const double x = peak_direct(a);
        if (!(x >= 0x1p-450 && x <= 0x1p450)) return false;
        const auto bits = fits(a, x, budget / 2) ? budget - budget / 2 : 0;
        if (!b.contiguous_rows()) return transposed(a, b, out, symmetric, x, bits);
        return doubles(a, b, out, b.cols(), symmetric, x, peak_direct(b), bits);
    } else {
        if (!b.contiguous_rows() || k % 8 || a.rows() % 8 || k > 64 || b.cols() > 64) return false;
        const auto y = peak_direct(b);
        if (!y || !std::isfinite(y)) return false;
        const bool grid = fits(b, y, budget - budget / 2);
        // Widen once for every eight-row group, so all column
        // groups can share the converted values and their row bounds.
        alignas(64) double scratch[8 * 64];
        for (std::size_t i = 0; i < a.rows(); i += 8) {
            const auto x = rows512(scratch, k, a.at(i), a.row_stride(), k);
            if (!std::isfinite(x.peak)) return false;
            auto guard = Guard::make<T>(x.peak * y, k, x.row_sum * y);
            if (grid && x.peak && on_grid(scratch, 1, 8 * k, 0, x.peak, budget / 2)) guard.bound = 0;
            strip<false>(a, b, out, b.cols(), scratch, k, i, symmetric, guard);
        }
        return true;
    }
}
template bool direct512(const Operand<float>&, const Operand<float>&, float*, bool);
template bool direct512(const Operand<double>&, const Operand<double>&, double*, bool);
} // namespace radix::linalg::detail::simd
