#pragma once

#include <cmath>
#include <cstddef>

namespace radix::numeric {

// A common estimate for a sum of products with a shifted high word
// and a second FMA per term. Check input exponents before using it.
struct ShiftBound {
    double bias{}, bound{};

    static ShiftBound make(double product, std::size_t count) noexcept {
        const auto k = static_cast<double>(count);
        // B >= 4*k*max|a*b|. Starting at 1.5*B keeps the high part
        // in [B,2B) for all prefixes. The FMA residual has magnitude
        // at most u*B. Allow 8*k^2*u^2*B for rounding and accumulation
        // of the residuals. The exponent limits leave subnormal slack.
        const double base = std::scalbn(1., std::ilogb(product * k) + 3);
        return {1.5 * base, base * (k * k * 0x1p-103)};
    }
};

} // namespace radix::numeric
