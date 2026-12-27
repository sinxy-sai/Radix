#include <radix/arithmetic.hpp>
#include <radix/core/constants.hpp>
#include <radix/core/traits.hpp>
#include "kernels/dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace radix::arithmetic {
namespace detail {

template <bool Round, Real T> T integral_part(T x) noexcept {
    // The unbiased exponent determines how many low significand bits are fractional.
    using UInt = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr int fraction = NumericTraits<T>::digits - 1;
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    auto bits = std::bit_cast<UInt>(x);
    const int exponent = static_cast<int>((bits >> fraction) & (2 * bias + 1)) - bias;
    if (exponent < 0) {
        if constexpr (Round) {
            if (exponent == -1) return std::copysign(T{1}, x);
        }
        return std::copysign(T{0}, x);
    }
    if (exponent >= fraction) return x; // Also preserves infinities and NaNs.
    const UInt mask = (UInt{1} << (fraction - exponent)) - 1;
    // Add exactly half an integer in the encoded magnitude before clearing
    // fractional bits. Carry into the exponent handles the next power of two.
    if constexpr (Round) bits += (mask >> 1) + 1;
    return std::bit_cast<T>(bits & ~mask);
}

template <Direction Kernel, Real T> T portable_integral(T x) noexcept {
    const T t = integral_part<Kernel == Direction::round>(x);
    if constexpr (Kernel == Direction::nearest) {
        const auto d = std::abs(x - t);
        // A half-integer's integral part fits in 52 bits.
        if (d > T{.5} || (d == T{.5} && (static_cast<std::uint64_t>(std::abs(t)) & 1)))
            return t + std::copysign(T{1}, x);
    }
    if constexpr (Kernel == Direction::floor) return t > x ? t - T{1} : t;
    if constexpr (Kernel == Direction::ceil) return t < x ? t + T{1} : t;
    return t;
}

template <bool Nearest, Real T> T integer_remainder(T x, T y) noexcept {
    if (!std::isfinite(x) || std::isnan(y) || y == 0) return constants::quiet_nan<T>;
    const T ax = arithmetic::abs(x), ay = arithmetic::abs(y);
    if (ax < ay) {
        if constexpr (Nearest)
            if (ax > ay - ax) return x < 0 ? ay - ax : ax - ay;
        return x;
    }
    if (ax == ay) return std::copysign(T{0}, x);
    // Represent both normal and subnormal operands as an integer times
    // a power of two. Reduce several exponent bits per division.
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr int fraction = NumericTraits<T>::digits - 1;
    constexpr U hidden = U{1} << fraction;
    const U a = std::bit_cast<U>(ax), b = std::bit_cast<U>(ay);
    const auto ea = static_cast<int>(a >> fraction), eb = static_cast<int>(b >> fraction);
    const std::uint64_t divisor = (b & (hidden - 1)) | (eb ? hidden : 0);
    std::uint64_t r = (a & (hidden - 1)) | (ea ? hidden : 0);
    int delta = std::max(1, ea) - std::max(1, eb);
    constexpr int step = 63 - fraction;
    while (delta > step) {
        r = (r << step) % divisor;
        if (!r) return std::copysign(T{0}, x);
        delta -= step;
    }
    // Any earlier division is shifted by at least one bit. Only the
    // last quotient bit is needed when an IEEE remainder is exactly tied.
    const auto dividend = r << delta;
    r = dividend % divisor;
    if (!r) return std::copysign(T{0}, x);
    if constexpr (Nearest) {
        if (r > divisor - r || (r == divisor - r && ((dividend / divisor) & 1))) {
            r = divisor - r;
            x = -x;
        }
    }
    const int shift = fraction - (static_cast<int>(std::bit_width(r)) - 1);
    const int exponent = std::max(1, eb);
    const U encoded = shift < exponent ? (U(exponent - shift - 1) << fraction) + static_cast<U>(r << shift)
                                       : static_cast<U>(r << (exponent - 1));
    return std::copysign(std::bit_cast<T>(encoded), x);
}

template float integer_remainder<false>(float, float) noexcept;
template float integer_remainder<true>(float, float) noexcept;
template double integer_remainder<false>(double, double) noexcept;
template double integer_remainder<true>(double, double) noexcept;

constinit std::atomic<bool> use_rounding{};
constinit std::atomic<bool> use_remainder{};

template <Direction D, Real T> T resolve_integral(T x) noexcept {
#ifdef RADIX_HAS_AVX2
    if (backend::avx2_enabled()) {
        use_rounding.store(true, std::memory_order_relaxed);
        return native_integral<D>(x);
    }
#endif
    return portable_integral<D>(x);
}
template <bool Nearest, Real T> T resolve_remainder(T x, T y) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::fma_enabled()) {
        use_remainder.store(true, std::memory_order_relaxed);
        return native_remainder<Nearest>(x, y);
    }
#endif
    return integer_remainder<Nearest>(x, y);
}

#ifndef RADIX_HAS_AVX2
template <Direction D, Real T> T native_integral(T x) noexcept {
    return portable_integral<D>(x);
}
template float native_integral<Direction::trunc>(float) noexcept;
template double native_integral<Direction::trunc>(double) noexcept;
template float native_integral<Direction::floor>(float) noexcept;
template double native_integral<Direction::floor>(double) noexcept;
template float native_integral<Direction::ceil>(float) noexcept;
template double native_integral<Direction::ceil>(double) noexcept;
template float native_integral<Direction::round>(float) noexcept;
template float native_integral<Direction::nearest>(float) noexcept;
template double native_integral<Direction::round>(double) noexcept;
template double native_integral<Direction::nearest>(double) noexcept;
#endif
#ifndef RADIX_HAS_FMA
template <bool Nearest, Real T> T native_remainder(T x, T y) noexcept {
    return integer_remainder<Nearest>(x, y);
}
template float native_remainder<false>(float, float) noexcept;
template float native_remainder<true>(float, float) noexcept;
template double native_remainder<false>(double, double) noexcept;
template double native_remainder<true>(double, double) noexcept;
#endif

// Inline callers in other translation units need these symbols even
// when the compiler inlines every use within this object.
template float resolve_integral<Direction::trunc>(float) noexcept;
template double resolve_integral<Direction::trunc>(double) noexcept;
template float resolve_integral<Direction::floor>(float) noexcept;
template double resolve_integral<Direction::floor>(double) noexcept;
template float resolve_integral<Direction::ceil>(float) noexcept;
template double resolve_integral<Direction::ceil>(double) noexcept;
template float resolve_integral<Direction::round>(float) noexcept;
template float resolve_integral<Direction::nearest>(float) noexcept;
template double resolve_integral<Direction::round>(double) noexcept;
template double resolve_integral<Direction::nearest>(double) noexcept;
template float resolve_remainder<false>(float, float) noexcept;
template float resolve_remainder<true>(float, float) noexcept;
template double resolve_remainder<false>(double, double) noexcept;
template double resolve_remainder<true>(double, double) noexcept;

} // namespace detail

} // namespace radix::arithmetic
