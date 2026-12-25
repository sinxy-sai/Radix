#pragma once

#include <radix/core/types.hpp>

#include <climits>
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

}  // namespace radix
