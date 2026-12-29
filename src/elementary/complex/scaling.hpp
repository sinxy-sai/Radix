#pragma once

#include "elementary/kernels/rounding.hpp"

#include <cmath>
#include <limits>

namespace radix::elementary::detail {

inline constexpr double ln2_tail = 0x1.abc9e3b39803fp-56;

// Near a rounding boundary the two-word approximation may not
// distinguish a tie, especially after scaling to the subnormal grid.
inline bool ambiguous_scale(numeric::Split<double> p, int shift) noexcept {
    if (!backend::math::within_limit(p, backend::math::refined_limit)) return true;
    // The product need not be normalized. Test the combined exponent,
    // including the high word, before ruling out a subnormal midpoint.
    if (shift >= 0 || !p.hi || std::abs(p.lo) > std::abs(p.hi) * 0x1p-80 || std::ilogb(p.hi) + shift >= -1022)
        return false;
    const double units = std::ldexp(std::abs(p.hi), shift + 1074);
    return units - std::floor(units) == .5;
}

// Carry exponents separately until after the products. For example,
// exp(710+i*2^-1074) has a finite imaginary part and an infinite real part.
inline double rescale(numeric::Split<double> p, int shift) noexcept {
    if (!shift || !p.hi) return p.hi;
    if (shift < 0 && p.lo && std::ilogb(p.hi) + shift < -1022) {
        // A double rounding can only occur at an exact half step of
        // the subnormal grid. Take the side indicated by the low word.
        const double units = std::ldexp(std::abs(p.hi), shift + 1074);
        if (units - std::floor(units) == .5)
            p.hi = std::nextafter(p.hi, std::copysign(std::numeric_limits<double>::infinity(), p.lo));
    }
    return std::ldexp(p.hi, shift);
}

} // namespace radix::elementary::detail
