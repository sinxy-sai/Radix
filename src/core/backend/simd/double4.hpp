#pragma once

#include <radix/core/types.hpp>
#include <immintrin.h>

namespace radix::backend::avx2 {

// A four-lane value lets the compensated kernels keep exactly the same
// operations, including scalar constants, for both input precisions.
struct D4 {
    __m256d v;
    D4() = default;
    D4(__m256d x) noexcept : v(x) {}
    D4(double x) noexcept : v(_mm256_set1_pd(x)) {}
    friend D4 operator+(const D4& x, const D4& y) noexcept { return _mm256_add_pd(x.v, y.v); }
    friend D4 operator-(const D4& x, const D4& y) noexcept { return _mm256_sub_pd(x.v, y.v); }
    friend D4 operator*(const D4& x, const D4& y) noexcept { return _mm256_mul_pd(x.v, y.v); }
    friend D4 operator/(const D4& x, const D4& y) noexcept { return _mm256_div_pd(x.v, y.v); }
};

inline D4 select(__m256d mask, const D4& yes, const D4& no) noexcept {
    return _mm256_blendv_pd(no.v, yes.v, mask);
}

inline __m256d magnitude(const D4& x) noexcept {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x.v);
}

inline bool all(__m256d mask) noexcept {
    return _mm256_movemask_pd(mask) == 15;
}

template <bool Broadcast, Real T> D4 load_group(VectorView<T> a, std::size_t i) noexcept {
    if constexpr (Broadcast) {
        if (a.size() == 1) return static_cast<double>(a[0]);
    }
    if constexpr (std::same_as<T, float>)
        return _mm256_cvtps_pd(_mm_loadu_ps(a.data() + i));
    else
        return _mm256_loadu_pd(a.data() + i);
}

} // namespace radix::backend::avx2
