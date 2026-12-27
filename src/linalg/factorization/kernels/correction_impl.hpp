#pragma once

#include "correction.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/numeric/accumulator.hpp"
#include <radix/core/workspace.hpp>

#include <algorithm>
#include <bit>
#include <limits>

namespace radix::linalg::detail {
namespace {

using namespace backend::simd;

RADIX_KERNEL_INLINE unsigned uncertain(V v, V tolerance) noexcept {
    const V largest = splat(std::numeric_limits<double>::max());
#ifdef RADIX_SIMD_512
    const auto valid =
        _mm512_cmp_pd_mask(v, tolerance, _CMP_GE_OQ) & _mm512_cmp_pd_mask(v, largest, _CMP_LE_OQ);
#else
    const auto valid = _mm256_movemask_pd(
        _mm256_and_pd(_mm256_cmp_pd(v, tolerance, _CMP_GE_OQ), _mm256_cmp_pd(v, largest, _CMP_LE_OQ)));
#endif
    return ((1u << lanes) - 1) ^ static_cast<unsigned>(valid);
}

RADIX_COLD void replay_column(const Correction& m, std::size_t i, std::size_t j) {
    const auto n = m.a.cols();
    numeric::Accumulator<double> sum;
    sum.add(m.rhs(i, j));
    for (std::size_t k = 0; k < n; ++k) sum.product(-m.a(i, k), m.x(k, j));
    const auto correction = sum.correction(n + 1);
    const double v = correction ? *correction : numeric::exact<double>(n + 1, [&](std::size_t k) {
        return k < n ? std::pair{-m.a(i, k), m.x(k, j)} : std::pair{m.rhs(i, j), 1.};
    });
    if (m.loss && correction) m.loss[j] = std::max(m.loss[j], sum.lost());
    m.residual[i * m.x.cols() + j] = std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
}

// One compensated residual per right-hand side. For u = 2^-53 and a
// peak M of the computed low words, the final add in a step loses at most
// u*M/(1-u). The preceding add produces their rounded increment, bounded
// by (2+2u)*M, so the total error per step is below 3.1*u*M. Allow 4*u*M,
// plus an absolute floor for products rounded onto the subnormal grid.
struct Sums {
    V hi, lo, peak;
    RADIX_KERNEL_INLINE void begin(const double* b) noexcept {
        hi = unaligned(b);
        lo = peak = splat(0.);
    }
    RADIX_KERNEL_INLINE void step(V a, V b) noexcept {
        const V p = times(a, b);
        const V next = minus(hi, p);
        const V z = minus(hi, next);
        const V error = plus(minus(hi, plus(next, z)), minus(z, p));
        lo = plus(lo, plus(error, minus_product(a, b, p)));
        peak = greater(peak, absolute(lo));
        hi = next;
    }
    RADIX_KERNEL_INLINE V finish(const Correction& m, std::size_t i, std::size_t j) const {
        const V v = plus(hi, lo);
        // 4*u*2^34 = 2^-17. A square matrix has fewer than 2^31 rows on
        // a 64-bit host, so 2^-1004 covers 2^34 times the underflow losses.
        auto guard = madd(peak, splat(static_cast<double>(m.a.cols()) * 0x1p-17), splat(0x1p-1004));
        // Zero throughout the low-word history means each increment
        // vanished exactly, provided FMA preserved all product bits.
        if (m.exact_product_tails) {
#ifdef RADIX_SIMD_512
            guard = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(peak, splat(0.), _CMP_NEQ_UQ), guard);
#else
            guard = _mm256_andnot_pd(_mm256_cmp_pd(peak, splat(0.), _CMP_EQ_OQ), guard);
#endif
        }
        auto* p = m.residual + i * m.x.cols() + j;
        write_unaligned(p, v);
        auto retry = uncertain(absolute(v), guard);
        if (!retry) return absolute(v);
        do {
            replay_column(m, i, j + std::countr_zero(retry));
            retry &= retry - 1;
        } while (retry);
        return absolute(unaligned(p));
    }
};

template <int Rows>
RADIX_KERNEL_INLINE void correct_rows(const Correction& m, std::size_t i, std::size_t j, V& norms, V& peaks) {
    Sums sums[Rows];
    for (int d = 0; d < Rows; ++d) sums[d].begin(m.rhs.row(i + d).data() + j);
    const auto* x = m.x.storage().data() + j;
    for (std::size_t k = 0; k < m.a.cols(); ++k) {
        const V b = unaligned(x + k * m.x.row_stride());
        for (int d = 0; d < Rows; ++d) sums[d].step(splat(m.a(i + d, k)), b);
    }
    for (int d = 0; d < Rows; ++d) {
        norms = greater(norms, sums[d].finish(m, i + d, j));
        // A nonfinite residual was replayed. Ignore its NaN low word
        // without losing any previously recorded finite peak.
        peaks = greater(sums[d].peak, peaks);
    }
}

// B = 4 * ||A||_inf * ||X||_inf keeps every partial sum within
// [0.74 B, 1.26 B]. Subtracting successive high words is exact by
// Sterbenz's lemma. The second FMA recovers the missing product bits.
// The caller tests the absolute error budget on the final solution.
template <int Rows>
RADIX_KERNEL_INLINE void shifted_rows(const Correction& m, std::size_t i, std::size_t j, V& norms,
                                      const double* x, std::size_t stride) {
    V high[Rows], low[Rows];
    const auto bias = splat(m.bias);
    for (int d = 0; d < Rows; ++d) {
        high[d] = bias;
        low[d] = splat(0.);
    }
    const auto n = m.a.cols();
    for (std::size_t begin = 0; begin < n; begin += residual_panel) {
        V part[Rows]{};
        const auto end = std::min(begin + residual_panel, n);
        for (std::size_t k = begin; k < end; ++k) {
            const V b = unaligned(x + k * stride);
            for (int d = 0; d < Rows; ++d) {
                const V a = splat(m.a(i + d, k));
                const V next = minus_product(a, b, high[d]);
                part[d] = plus(part[d], minus_product(a, b, minus(high[d], next)));
                high[d] = next;
            }
        }
        for (int d = 0; d < Rows; ++d) low[d] = plus(low[d], part[d]);
    }
    for (int d = 0; d < Rows; ++d) {
        const auto rhs = unaligned(m.rhs.row(i + d).data() + j);
        const auto value = plus(plus(minus(high[d], bias), rhs), low[d]);
        write_unaligned(m.residual + (i + d) * m.x.cols() + j, value);
        norms = greater(norms, absolute(value));
    }
}

void shifted_residuals(const Correction& m, std::size_t j) {
    constexpr std::size_t block = lanes == 8 ? 8 : 4;
    memory::Workspace scratch;
    const double* x = m.x.storage().data() + j;
    std::size_t stride = m.x.row_stride();
    if (m.a.cols() >= 192) {
        auto* packed = scratch.get<double>(m.a.cols() * lanes).data();
        for (std::size_t i = 0; i < m.a.cols(); ++i)
            write_unaligned(packed + i * lanes, unaligned(x + i * stride));
        x = packed;
        stride = lanes;
    }
    auto norms = splat(0.);
    std::size_t i = 0;
    for (; i + block <= m.a.rows(); i += block) shifted_rows<block>(m, i, j, norms, x, stride);
    for (; i < m.a.rows(); ++i) shifted_rows<1>(m, i, j, norms, x, stride);
    write_unaligned(m.norms + j, norms);
}

} // namespace

#ifdef RADIX_SIMD_512
void correct512(const Correction& m, std::size_t j) {
#else
void correct256(const Correction& m, std::size_t j) {
#endif
    if (m.bias) return shifted_residuals(m, j);
    constexpr std::size_t unroll = lanes == 8 ? 4 : 2;
    auto norms = splat(0.), peaks = splat(0.);
    if (m.loss) write_unaligned(m.loss + j, splat(0.));
    std::size_t i = 0;
    for (; i + unroll <= m.a.rows(); i += unroll) correct_rows<unroll>(m, i, j, norms, peaks);
    for (; i < m.a.rows(); ++i) correct_rows<1>(m, i, j, norms, peaks);
    write_unaligned(m.norms + j, norms);
    if (m.loss) {
        const auto scalar = times(unaligned(m.loss + j), splat(4.));
        const auto vector = times(peaks, splat(static_cast<double>(m.a.cols()) * 0x1p-51));
        write_unaligned(m.loss + j, greater(scalar, vector));
    }
}

} // namespace radix::linalg::detail
