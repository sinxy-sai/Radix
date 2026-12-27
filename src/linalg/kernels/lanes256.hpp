#pragma once

#include "dispatch.hpp"

#include <algorithm>
#include <immintrin.h>

namespace radix::linalg::detail::simd {
namespace {

RADIX_KERNEL_INLINE __m256d load(const double* p) noexcept {
    return _mm256_loadu_pd(p);
}
RADIX_KERNEL_INLINE __m256d load(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}
RADIX_KERNEL_INLINE __m256d magnitude(__m256d v) noexcept {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.), v);
}

// Four independent compensated binary64 reductions. With a zero initial low
// part, |RN(r + product_error)| <= 3 * peak by differencing consecutive lows.
// The two rounding errors per update therefore sum to less than 8*u*peak,
// u = 2^-53. Subnormal additions of binary64 operands are exact.
struct Lanes {
    __m256d hi{}, lo{}, peak{};

    template <bool Bound> RADIX_KERNEL_INLINE void add(__m256d value, __m256d error) noexcept {
        const auto next = _mm256_add_pd(hi, value);
        const auto z = _mm256_sub_pd(next, hi);
        const auto residual =
            _mm256_add_pd(_mm256_sub_pd(hi, _mm256_sub_pd(next, z)), _mm256_sub_pd(value, z));
        hi = next;
        lo = _mm256_add_pd(lo, _mm256_add_pd(residual, error));
        if constexpr (Bound) peak = _mm256_max_pd(peak, magnitude(lo));
    }

    template <bool Residual, bool Bound = true>
    RADIX_KERNEL_INLINE __m256d product(__m256d a, __m256d b) noexcept {
        const auto p = _mm256_mul_pd(a, b);
        if constexpr (Residual)
            add<Bound>(p, _mm256_fmsub_pd(a, b, p));
        else
            add<Bound>(p, _mm256_setzero_pd());
        return p;
    }

    RADIX_KERNEL_INLINE void accumulate(__m256d x, __m256d y) noexcept { product<true>(x, y); }

    // Each of the three horizontal stages combines the two high parts
    // with TwoSum, then accumulates their residual and both low parts.
    RADIX_KERNEL_INLINE void fold(Lanes other) noexcept {
        peak = _mm256_max_pd(peak, other.peak);
        add<true>(other.hi, other.lo);
    }

    template <int Permute> RADIX_KERNEL_INLINE Lanes permuted() const noexcept {
        return {_mm256_permute4x64_pd(hi, Permute), _mm256_permute4x64_pd(lo, Permute),
                _mm256_permute4x64_pd(peak, Permute)};
    }

    template <class Fn> void unpack(std::size_t n, std::size_t width, const Fn& fn) const {
        alignas(32) double h[4], l[4], e[4];
        _mm256_store_pd(h, hi);
        _mm256_store_pd(l, lo);
        _mm256_store_pd(e, _mm256_mul_pd(peak, _mm256_set1_pd(double(n) * 0x1p-50)));
        for (std::size_t j = 0; j < width; ++j) fn(j, h[j], l[j], e[j]);
    }
};

RADIX_KERNEL_INLINE double low(__m256d v) noexcept {
    return _mm_cvtsd_f64(_mm256_castpd256_pd128(v));
}

RADIX_KERNEL_INLINE double horizontal(__m256d v) noexcept {
    auto h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}

// Every binary32 product is exact in binary64. Track the sum of magnitudes
// alongside the sum. At fewer than 2^50 steps, 4*n*u times the computed
// magnitude sum bounds the absolute error, including its own rounding.
struct FloatProducts {
    __m256d hi{}, absolute{};

    RADIX_KERNEL_INLINE void accumulate(__m256d a, __m256d b) noexcept {
        hi = _mm256_fmadd_pd(a, b, hi);
        absolute = _mm256_fmadd_pd(magnitude(a), magnitude(b), absolute);
    }

    template <class Fn> void unpack(std::size_t n, std::size_t width, const Fn& fn) const {
        alignas(32) double h[4], e[4];
        _mm256_store_pd(h, hi);
        _mm256_store_pd(e, _mm256_mul_pd(absolute, _mm256_set1_pd(double(n) * 0x1p-51)));
        for (std::size_t j = 0; j < width; ++j) fn(j, h[j], 0., e[j]);
    }
};

} // namespace
} // namespace radix::linalg::detail::simd
