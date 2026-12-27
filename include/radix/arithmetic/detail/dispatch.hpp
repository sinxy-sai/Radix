#pragma once

#include <radix/core/traits.hpp>
#include <atomic>
#include <bit>
#include <type_traits>

#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && !defined(__clang__)
#include <smmintrin.h>
#endif

namespace radix::arithmetic::detail {

enum class Direction { trunc, floor, ceil, round, nearest };

// Lazy resolution also covers calls from global constructors. True only
// when the corresponding native object and CPU feature are both present.
extern std::atomic<bool> use_rounding;
extern std::atomic<bool> use_remainder;
template<Direction D, Real T> T native_integral(T x) noexcept;
template<Direction D, Real T> T resolve_integral(T x) noexcept;
template<bool Nearest, Real T> T native_remainder(T x, T y) noexcept;
template<bool Nearest, Real T> T resolve_remainder(T x, T y) noexcept;

// The predecessor of 1/2 keeps the input immediately below a tie
// below the next integer. At a tie the biased sum rounds to the integer.
template<Real T>
inline T round_bias(T x) noexcept {
    using U = radix::detail::RealWord<T>;
    constexpr T bias = std::same_as<T, float> ? T(0x1.fffffep-2f) : T(0x1.fffffffffffffp-2);
    return std::bit_cast<T>(std::bit_cast<U>(bias) | radix::detail::sign_bits(x));
}

template<Direction D, Real T>
inline T integral(T x) noexcept {
    if (!use_rounding.load(std::memory_order_relaxed)) return resolve_integral<D>(x);
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && !defined(__clang__)
    // MSVC supports individual SSE4.1 intrinsics in a baseline x64
    // translation unit. The flag above is set only after AVX2 detection.
    // Keep the common scalar operation in the caller, avoiding a second call.
    constexpr int mode = _MM_FROUND_NO_EXC |
        (D == Direction::floor ? _MM_FROUND_TO_NEG_INF :
         D == Direction::ceil ? _MM_FROUND_TO_POS_INF :
         D == Direction::nearest ? _MM_FROUND_TO_NEAREST_INT : _MM_FROUND_TO_ZERO);
    if constexpr (D == Direction::round) x += round_bias(x);
    if constexpr (std::same_as<T, float>)
        return _mm_cvtss_f32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss(x), mode));
    else
        return _mm_cvtsd_f64(_mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x), mode));
#else
    return native_integral<D>(x);
#endif
}

}  // namespace radix::arithmetic::detail
