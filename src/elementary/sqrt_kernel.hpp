#pragma once

#include <radix/core/constants.hpp>
#include <radix/core/traits.hpp>
#include <cmath>
#include <cstdint>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace radix::elementary::detail {

template<Real T>
T digit_sqrt(T x) noexcept {
    if (x < 0) return constants::quiet_nan<T>;
    if (x == 0 || !std::isfinite(x)) return x;

    // Normalize even subnormals to x = m * 2^e, 1 <= m < 4, e even.
    int e;
    T m = std::frexp(x, &e) * 2;
    --e;
    if (e % 2 != 0) {
        m *= 2;
        --e;
    }

    // Compute floor(sqrt(m * 2^(2p-2))). Feed the significand from
    // the left two bits at a time, then shift in zeros for the low bits.
    constexpr int p = NumericTraits<T>::digits;
    auto pairs = static_cast<std::uint64_t>(std::ldexp(m, 62));
    std::uint64_t root = 0, remainder = 0;
    for (int i = 0; i < p; ++i) {
        remainder = (remainder << 2) | (pairs >> 62);
        pairs <<= 2;
        const auto trial = 4 * root + 1;  // (2r + 1)^2 - (2r)^2
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            ++root;
        }
    }

    // Midpoint squared = root^2 + root + 1/4. An integer remainder cannot tie.
    if (remainder > root) ++root;
    return std::ldexp(static_cast<T>(root), e / 2 - (p - 1));
}

// SSE2 is part of the x86-64 baseline, independent of AVX2 dispatch.
// Round in the requested format, including for a single float.
template<Real T>
inline T scalar_sqrt(T x) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if constexpr (std::same_as<T, float>)
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
    else
        return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#else
    return digit_sqrt(x);
#endif
}

}  // namespace radix::elementary::detail
