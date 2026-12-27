#pragma once

#include <radix/core/types.hpp>

#include <bit>
#include <climits>
#include <type_traits>
#include <limits>

namespace radix {

// Precision policy shared by all real scalar kernels. digits includes the leading bit.
template<Real T>
struct NumericTraits {
    using accumulator_type = double;
    static constexpr bool compensated = true;
    static constexpr int bits = sizeof(T) * CHAR_BIT;
    static constexpr int digits = std::numeric_limits<T>::digits;
    static constexpr T epsilon = std::numeric_limits<T>::epsilon();
    static constexpr T min_normal = std::numeric_limits<T>::min();
    static constexpr T min_subnormal = std::numeric_limits<T>::denorm_min();
    static constexpr T max_finite = std::numeric_limits<T>::max();

    // A product of two p-bit significands may need up to 2p bits.
    static constexpr bool needs_product_residual =
        2 * digits > std::numeric_limits<accumulator_type>::digits;
};

namespace detail {

// Both supported binary formats order nonnegative magnitudes by their
// unsigned encoding. Classification must not quiet a signaling NaN.
// This also avoids a CRT call per finite check on MSVC.
template<Real T>
using RealWord = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;

template<Real T>
inline constexpr auto infinity_bits = std::bit_cast<RealWord<T>>(std::numeric_limits<T>::infinity());

template<Real T>
inline constexpr auto sign_mask = RealWord<T>{1} << (NumericTraits<T>::bits - 1);

template<Real T>
[[nodiscard]] constexpr RealWord<T> sign_bits(T x) noexcept {
    return std::bit_cast<RealWord<T>>(x) & sign_mask<T>;
}

template<Real T>
[[nodiscard]] constexpr RealWord<T> magnitude_bits(T x) noexcept {
    return std::bit_cast<RealWord<T>>(x) & ~sign_mask<T>;
}

template<Real T>
[[nodiscard]] constexpr bool is_finite(T x) noexcept {
    return magnitude_bits(x) < infinity_bits<T>;
}

}  // namespace detail
}  // namespace radix
