#pragma once
#include "../tridiagonal.hpp"
#include "core/backend/simd/fp64.hpp"
#include <radix/core/workspace.hpp>
#include <limits>

namespace radix::linalg::detail {
namespace {
using namespace backend::simd;
struct Pair {
    V hi, lo;
};
RADIX_KERNEL_INLINE Pair sum_words(V x, V y) noexcept {
    const auto s = plus(x, y), z = minus(s, x);
    return {s, plus(minus(x, minus(s, z)), minus(y, z))};
}
RADIX_KERNEL_INLINE Pair add_words(Pair x, Pair y) noexcept {
    const auto s = sum_words(x.hi, y.hi);
    return {s.hi, plus(s.lo, plus(x.lo, y.lo))};
}
RADIX_KERNEL_INLINE Pair times_words(Pair x, Pair y) noexcept {
    const auto p = times(x.hi, y.hi);
    const auto cross = madd(x.hi, y.lo, times(x.lo, y.hi));
    return {p, minus(cross, minus_product(x.hi, y.hi, p))};
}
RADIX_KERNEL_INLINE Pair broadcast(numeric::Split<double> x) noexcept {
    return {splat(x.hi), splat(x.lo)};
}
RADIX_KERNEL_INLINE V gap_radius(V a) noexcept {
#ifdef RADIX_SIMD_512
    const auto unit = _mm512_castsi512_pd(
        _mm512_and_si512(_mm512_castpd_si512(a), _mm512_set1_epi64(0x7ff0000000000000LL)));
    const auto side = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(unit, absolute(a), _CMP_EQ_OQ), splat(0x1p-53),
                                           splat(0x1p-54));
#else
    const auto unit = _mm256_and_pd(a, splat(std::numeric_limits<double>::infinity()));
    const auto side =
        _mm256_blendv_pd(splat(0x1p-53), splat(0x1p-54), _mm256_cmp_pd(unit, absolute(a), _CMP_EQ_OQ));
#endif
    return times(unit, side);
}
RADIX_KERNEL_INLINE bool supported(V b, V v) noexcept {
#ifdef RADIX_SIMD_512
    const auto valid = _mm512_cmp_pd_mask(absolute(v), splat(0x1p-400), _CMP_GE_OQ) |
                       _mm512_cmp_pd_mask(b, splat(0.), _CMP_EQ_OQ);
    return (valid & _mm512_cmp_pd_mask(absolute(v), splat(0x1p400), _CMP_LE_OQ)) == 255;
#else
    const auto valid = _mm256_or_pd(_mm256_cmp_pd(absolute(v), splat(0x1p-400), _CMP_GE_OQ),
                                    _mm256_cmp_pd(b, splat(0.), _CMP_EQ_OQ));
    return _mm256_movemask_pd(_mm256_and_pd(valid, _mm256_cmp_pd(absolute(v), splat(0x1p400), _CMP_LE_OQ))) ==
           15;
#endif
}
} // namespace

// SIMD lanes are independent right-hand sides. The forward pass keeps
// unnormalized error words. Normalize each result during the reverse pass.
#ifdef RADIX_SIMD_512
bool sweep512(std::span<const TridiagonalRow> rows, MatrixView<double> b, Matrix<double>& x,
              std::size_t first, std::size_t cols) {
#else
bool sweep256(std::span<const TridiagonalRow> rows, MatrixView<double> b, Matrix<double>& x,
              std::size_t first, std::size_t cols) {
#endif
    const auto n = rows.size();
    memory::Workspace scratch;
    auto* errors = scratch.get<double>(n * cols).data();
    const Pair zero{splat(0.), splat(0.)};
    auto peak = splat(0.);
    for (std::size_t i = 0; i < n; ++i) {
        const auto inv = broadcast(rows[i].inverse), f = broadcast(rows[i].forward);
        const auto scale = splat(rows[i].scale);
        auto* hi = x.data() + i * x.cols() + first;
        auto* lo = errors + i * cols;
        const auto* in = b.row(i).data() + first;
        for (std::size_t j = 0; j < cols; j += lanes) {
            const auto original = unaligned(in + j);
            const auto rhs = times(original, scale);
            if (!supported(original, rhs)) return false;
            peak = greater(peak, absolute(rhs));
            const auto prior = i ? Pair{unaligned(hi + j - x.cols()), read(lo + j - cols)} : zero;
            const auto current = add_words(times_words({rhs, splat(0.)}, inv), times_words(prior, f));
            write_unaligned(hi + j, current.hi);
            write(lo + j, current.lo);
        }
    }
    auto error = splat(-std::numeric_limits<double>::infinity());
    for (auto i = n; i-- > 0;) {
        const auto f = broadcast(rows[i].left);
        auto* hi = x.data() + i * x.cols() + first;
        auto* lo = errors + i * cols;
        for (std::size_t j = 0; j < cols; j += lanes) {
            const auto prior = i + 1 < n ? Pair{unaligned(hi + j + x.cols()), read(lo + j + cols)} : zero;
            const auto value = add_words({unaligned(hi + j), read(lo + j)}, times_words(prior, f));
            const auto y = sum_words(value.hi, value.lo);
            error = greater(error, minus(absolute(y.lo), gap_radius(y.hi)));
            write_unaligned(hi + j, y.hi);
            write(lo + j, y.lo);
        }
    }
    return peak_lane(error) < -peak_lane(peak) * 0x1p-86;
}
} // namespace radix::linalg::detail
