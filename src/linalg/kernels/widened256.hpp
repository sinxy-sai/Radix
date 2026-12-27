#pragma once

#include "estimate.hpp"
#include "lanes256.hpp"

namespace radix::linalg::detail::simd {
namespace {

// Positive shifted prefixes let one unsigned max follow a 4-lane
// sum or dot. The high 32 bits dominate the binary64 order. Maximizing
// the low 32 independently can only increase the bound. Any excursion
// below zero stays visible in the sign bit of the maximum.
template <bool Dot>
RADIX_KERNEL_INLINE std::optional<FloatEstimate> shifted(VectorView<float> x, VectorView<float> y) noexcept {
    const auto t = load(x.data());
    const auto m = magnitude(Dot ? _mm256_mul_pd(t, load(y.data())) : t);
    const auto half = _mm_max_pd(_mm256_castpd256_pd128(m), _mm256_extractf128_pd(m, 1));
    const auto sample = _mm_cvtsd_f64(_mm_max_sd(half, _mm_unpackhi_pd(half, half)));
    const auto bits = std::bit_cast<std::uint64_t>(sample) & 0x7ff0000000000000ull;
    const double bias = std::bit_cast<double>(bits) * (x.size() <= 512 ? 64. : 256.);
    const auto base = _mm256_set1_pd(bias);
    auto a = base, b = base, c = base, d = base;
    auto u = _mm256_castpd_si256(base), v = u, w = u, z = u;
    const auto add = [&](__m256d& sum, __m256i& peak, std::size_t i) {
        const auto value = load(x.data() + i);
        if constexpr (Dot)
            sum = _mm256_fmadd_pd(value, load(y.data() + i), sum);
        else
            sum = _mm256_add_pd(value, sum);
        peak = _mm256_max_epu32(peak, _mm256_castpd_si256(sum));
    };
    auto end = x.size() / 16 * 16;
    for (std::size_t i = 0; i < end; i += 16) {
        add(a, u, i);
        add(b, v, i + 4);
        add(c, w, i + 8);
        add(d, z, i + 12);
    }
    for (; end + 4 <= x.size(); end += 4) add(a, u, end);
    const auto peak = _mm256_castsi256_pd(_mm256_max_epu32(_mm256_max_epu32(u, v), _mm256_max_epu32(w, z)));
    if (_mm256_movemask_pd(peak)) return std::nullopt;
    const auto ab = _mm256_add_pd(_mm256_sub_pd(a, base), _mm256_sub_pd(b, base));
    const auto cd = _mm256_add_pd(_mm256_sub_pd(c, base), _mm256_sub_pd(d, base));
    FloatEstimate estimate{horizontal(_mm256_add_pd(ab, cd)), 4. * horizontal(peak)};
    for (std::size_t i = end; i < x.size(); ++i) {
        const double p = Dot ? double(x[i]) * y[i] : x[i];
        estimate.total += p;
        estimate.scale += std::abs(p);
    }
    // Subtracting the nonnegative bias keeps each lane within its peak.
    // The grid check on a tie also needs the bias on the common grid.
    if (!(estimate.scale <= bias * 0x1p48)) return std::nullopt;
    return estimate;
}

template <bool Dot>
RADIX_KERNEL_INLINE FloatEstimate estimate(VectorView<float> a, VectorView<float> b) noexcept {
    if (a.size() >= 256)
        if (auto r = shifted<Dot>(a, b)) return *r;
    FloatProducts u, v, w, z;
    auto end = a.size() / 16 * 16;
    const auto add = [&](FloatProducts& c, std::size_t i) {
        c.accumulate(load(a.data() + i), Dot ? load(b.data() + i) : _mm256_set1_pd(1.));
    };
    for (std::size_t i = 0; i < end; i += 16) {
        add(u, i);
        add(v, i + 4);
        add(w, i + 8);
        add(z, i + 12);
    }
    for (; end + 4 <= a.size(); end += 4) add(u, end);
    const auto h = _mm256_add_pd(_mm256_add_pd(u.hi, v.hi), _mm256_add_pd(w.hi, z.hi));
    const auto scale =
        _mm256_add_pd(_mm256_add_pd(u.absolute, v.absolute), _mm256_add_pd(w.absolute, z.absolute));
    FloatEstimate s{horizontal(h), horizontal(scale)};
    for (auto i = end; i < a.size(); ++i) {
        const double p = Dot ? double(a[i]) * b[i] : a[i];
        s.total += p;
        s.scale += std::abs(p);
    }
    return s;
}

template <bool Dot> Accumulator<float> float_vector(VectorView<float> a, VectorView<float> b) noexcept {
    const auto s = estimate<Dot>(a, b);
    return Accumulator<float>::bounded(s.total, 0., s.radius(a.size()));
}

// Only scan for the smallest nonzero magnitude on ambiguous blocks.
RADIX_COLD bool exact_grid(VectorView<float> x, double small) noexcept {
    const auto threshold = _mm256_set1_pd(small);
    // Shift away the sign, then map either zero to UINT32_MAX.
    // Adding one after the unsigned minimum restores empty lanes to zero.
    auto minimum = _mm256_set1_epi32(-1);
    const auto one = _mm256_set1_epi32(1);
    std::size_t i = 0;
    const auto select = [&](__m256i m, std::size_t index) {
        const auto v = _mm256_castps_si256(_mm256_loadu_ps(x.data() + index));
        const auto mag = _mm256_slli_epi32(v, 1);
        return _mm256_min_epu32(m, _mm256_sub_epi32(mag, one));
    };
    auto a = minimum, b = minimum, c = minimum, d = minimum;
    for (; i + 32 <= x.size(); i += 32) {
        a = select(a, i);
        b = select(b, i + 8);
        c = select(c, i + 16);
        d = select(d, i + 24);
    }
    minimum = _mm256_min_epu32(_mm256_min_epu32(a, b), _mm256_min_epu32(c, d));
    for (; i + 8 <= x.size(); i += 8) minimum = select(minimum, i);
    const auto pairs = _mm_min_epu32(_mm256_castsi256_si128(minimum), _mm256_extracti128_si256(minimum, 1));
    const auto bits = _mm_srli_epi32(_mm_add_epi32(pairs, _mm_set1_epi32(1)), 1);
    const auto lo = _mm256_cvtps_pd(_mm_castsi128_ps(bits));
    const auto tiny = _mm256_cmp_pd(lo, threshold, _CMP_LT_OQ);
    const auto nonzero = _mm256_cmp_pd(lo, _mm256_setzero_pd(), _CMP_NEQ_OQ);
    if (_mm256_movemask_pd(_mm256_and_pd(tiny, nonzero))) return false;
    for (; i < x.size(); ++i)
        if (x[i] != 0 && std::abs(x[i]) < small) return false;
    return true;
}

template <bool Dot, bool Mean>
RADIX_COLD float retry(VectorView<float> a, VectorView<float> b, FloatEstimate s) {
    if constexpr (Dot) {
        if (a.size() >= 64) return refine_dot(a, b);
    }
    auto radius = s.radius(a.size());
    if constexpr (!Dot) {
        if (radix::detail::is_finite(s.scale) && exact_grid(a, s.grid_threshold())) {
            // The sum is exact. Scaling by a binary power cannot create
            // a binary64 rounding error even at binary32 exponent limits.
            if constexpr (!Mean) return static_cast<float>(s.total);
            if (std::has_single_bit(a.size())) return static_cast<float>(s.total / double(a.size()));
            radius = 0.;
        }
    }
    const auto sum = Accumulator<float>::bounded(s.total, 0., radius);
    if constexpr (Mean) return sum.finish_mean(a.size(), [&](std::size_t i) { return a[i]; });
    return sum.finish(a.size(), [&](std::size_t i) { return std::pair{a[i], Dot ? b[i] : 1.f}; });
}

template <bool Dot, bool Mean> RADIX_KERNEL_INLINE float direct(VectorView<float> a, VectorView<float> b) {
    const auto s = estimate<Dot>(a, b);
    const double n = Mean ? double(a.size()) : 1.;
    if (auto r = s.rounded(s.radius(a.size()), n)) return *r;
    return retry<Dot, Mean>(a, b, s);
}

template <bool Dot> Accumulator<float> float_blocks(VectorView<float> a, VectorView<float> b) noexcept {
    // Bound the length of each serial sum. Compensation between blocks
    // keeps the uncertainty narrow even when the input has millions of terms.
    constexpr auto block = single_block;
    if (a.size() <= block) return float_vector<Dot>(a, b);
    Accumulator<float> result;
    for (std::size_t first = 0; first < a.size(); first += block) {
        const auto n = std::min(block, a.size() - first);
        const auto y = Dot ? b.subspan(first, n) : VectorView<float>{};
        result.merge(float_vector<Dot>(a.subspan(first, n), y));
    }
    return result;
}

} // namespace
} // namespace radix::linalg::detail::simd
