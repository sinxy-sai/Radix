#pragma once

#include "gemm.hpp"
#include <radix/core/types.hpp>
#include <algorithm>
#include <cmath>

namespace radix::linalg::detail::simd {

inline constexpr std::size_t single_depth = 128;

struct Guard {
    double bias{}, bound{};

    template<Real T>
    static Guard make(double product, std::size_t count) noexcept {
        const double k = static_cast<double>(count);
        if constexpr (std::same_as<T, float>) {
            // Widened products are exact. A panel of depth d loses at
            // most (1+u)^d * d(d+1)/2 * u*P from its successive prefixes.
            // Allow one further rounding per panel merge and one for
            // each interval endpoint (k <= 8192, u = 2^-53).
            const double d = static_cast<double>(std::min(count, single_depth));
            const double panels = double((count - 1) / single_depth);
            return {0., product * (k * (0.51 * d + 1.6 + 1.01 * panels) * 0x1p-53)};
        } else {
            // B >= 4*k*max|a*b|. Starting at 1.5*B keeps the high part
            // in [B,2B) for all prefixes. The FMA residual has magnitude
            // at most u*B. Allow 8*k^2*u^2*B for rounding and accumulation
            // of the residuals. The exponent limits leave subnormal slack.
            const double base = std::scalbn(1., std::ilogb(product * k) + 3);
            return {1.5 * base, base * (k * k * 0x1p-103)};
        }
    }
};

}  // namespace radix::linalg::detail::simd
