#pragma once

#include "gemm.hpp"
#include "core/numeric/shift_bound.hpp"
#include <radix/core/types.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace radix::linalg::detail::simd {

inline constexpr std::size_t single_depth = 128;

struct Guard {
    double bias{}, bound{};
    std::size_t depth{kc};
    double local_bias{};

    // A paired result includes two shared corrections and the row
    // reduction: at most 1.5k residuals, each crossing fewer than 2k roundings.
    static Guard paired(std::size_t count) noexcept {
        const double k = static_cast<double>(count);
        const double base = std::scalbn(8., static_cast<int>(std::bit_width(count - 1)));
        return {1.5 * base, base * (3.1 * k * k * 0x1p-106)};
    }

    // B >= 4*k*P. Shorten the local chain when the global bound
    // grows. A segment uses its own smaller bias S. Its residuals
    // are <= u*S, and its final FastTwoSum contributes <= u*B.
    static Guard blocked(std::size_t count, int headroom) noexcept {
        const auto exponent = static_cast<int>(std::bit_width(count - 1));
        const double base = std::scalbn(4., exponent + headroom);
        const std::size_t limit = count > 4096 ? 256 : count > kc && headroom >= 3 ? 512 : kc;
        const auto d = std::min(count, limit);
        const double k = static_cast<double>(count);
        const double s = std::scalbn(4., static_cast<int>(std::bit_width(d - 1)) + headroom);
        const double blocks = static_cast<double>((count + d - 1) / d);
        // The local prefix sum costs at most (1+u)^d*d(d+3)/2
        // in units of u^2*S. Each residual passes through at most
        // two further additions per merge. k <= 16384 throughout.
        const double local = 0.51 * (static_cast<double>(d) + 3.) * k * s;
        const double merge = 2.1 * blocks * (k * s + blocks * base);
        return {1.5 * base, (local + merge) * 0x1p-106, d, 1.5 * s};
    }

    // When the full dot is too wide, a shorter prefix can still be
    // exact on the common grid. Only its merge needs compensation.
    static Guard grid_blocks(std::size_t count, int bits) noexcept {
        const auto d = std::size_t{1} << (53 - bits);
        const double base = std::scalbn(4., static_cast<int>(std::bit_width(count - 1)));
        return {1.5 * base, 0., d, 0.};
    }

    template<Real T>
    static Guard make(double product, std::size_t count,
                      double row_bound = std::numeric_limits<double>::infinity()) noexcept {
        const double k = static_cast<double>(count);
        if constexpr (std::same_as<T, float>) {
            // Widened products are exact. A panel of depth d loses at
            // most (1+u)^d * d(d+1)/2 * u*P from its successive prefixes.
            // Allow one further rounding per panel merge and one for
            // each interval endpoint (k <= 16384, u = 2^-53).
            const double d = static_cast<double>(std::min(count, single_depth));
            const double panels = double((count - 1) / single_depth);
            const auto uniform = product * (k * (0.51 * d + 1.6 + 1.01 * panels));
            // Alternatively, each exact product is rounded at most d times
            // within a panel, then once per merge. Sum |a_i| * max |b_i|
            // also bounds all prefixes. The 1% covers the row sum itself
            // (at most 16384 binary64 additions) and higher-order terms.
            const auto weighted = row_bound * (1.01 * (d + panels + 1.));
            return {0., std::min(uniform, weighted) * 0x1p-53};
        } else {
            const auto estimate = numeric::ShiftBound::make(product, count);
            return {estimate.bias, estimate.bound};
        }
    }
};

}  // namespace radix::linalg::detail::simd
