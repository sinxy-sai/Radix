#pragma once

#include "gemm.hpp"
#include <radix/core/types.hpp>
#include <algorithm>
#include <bit>
#include <cmath>

namespace radix::linalg::detail::simd {

inline constexpr std::size_t single_depth = 128;

struct Guard {
    double bias{}, bound{};

    // The product is bounded by 2^headroom. At most k rounded
    // residuals of magnitude <= uB enter the low sum. Rounding them and
    // summing their prefixes costs <= (1+u)^k * k(k+3)/2 * u^2 B.
    // A paired result also includes two shared corrections and the row
    // reduction: at most 1.5k residuals, each crossing fewer than 2k roundings.
    static Guard normalized(std::size_t count, bool paired, int headroom = 0) noexcept {
        const double k = static_cast<double>(count);
        const double base = std::scalbn(1., static_cast<int>(std::bit_width(count - 1)) +
                                           (paired ? 3 : 2) + headroom);
        // For long products a low part only sees its own depth block
        // plus one rounding for each subsequent block merge.
        const double depth = static_cast<double>(std::min(kc, count));
        const double merges = static_cast<double>((count - 1) / kc);
        const double cost = paired ? 3.1 * k * k : k * (0.51 * (depth + 3.) + 1.01 * merges);
        return {1.5 * base, base * (cost * 0x1p-106)};
    }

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
