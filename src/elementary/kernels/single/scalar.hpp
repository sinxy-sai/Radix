#pragma once

#include "power.hpp"
#include "elementary/scalar/sign.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace radix::backend::math {

// Scalar operations for kernels evaluating binary32 inputs in binary64.
template <class Ops> struct FloatScalar : Ops {
    using Vector = double;
    using Mask = bool;
    static bool positive(double x) noexcept { return x > 0. && std::isfinite(x); }
    static bool all(bool valid) noexcept { return valid; }
    static bool both(bool a, bool b) noexcept { return a && b; }
    static unsigned uncertain(double lo, double hi, bool valid = true) noexcept {
        return !valid || std::bit_cast<std::uint32_t>(float(lo)) != std::bit_cast<std::uint32_t>(float(hi));
    }
    static bool bounded(double x, double limit) noexcept { return std::abs(x) <= limit; }
    static double parity(double x, double code) noexcept {
        return std::bit_cast<std::uint64_t>(code) & 1u ? -x : x;
    }
    static double factor(double code, double) noexcept {
        const auto bits = std::bit_cast<std::uint64_t>(code);
        const auto base = std::bit_cast<std::uint64_t>(eighths[bits & 7]);
        return std::bit_cast<double>(base + ((bits >> 3) << 52));
    }
    static double abs(double x) noexcept { return std::abs(x); }
    static double sqrt(double x) noexcept { return std::sqrt(x); }
    static double minimum(double a, double b) noexcept {
        if constexpr (Ops::fused) return Ops::minimum(a, b);
        return std::min(a, b);
    }
    static double maximum(double a, double b) noexcept {
        if constexpr (Ops::fused) return Ops::maximum(a, b);
        return std::max(a, b);
    }
    static bool less(double a, double b) noexcept { return a < b; }
    static bool equal_zero(double x) noexcept { return x == 0.; }
    static double choose(bool m, double a, double b) noexcept { return m ? a : b; }
    static double with_sign(double v, double x) noexcept {
        return radix::elementary::detail::copy_sign<Ops>(v, x);
    }

    // Positive normal arguments. Center the mantissa in [3/4,3/2).
    static std::pair<double, double> normalize(double x) noexcept {
        const auto bits = std::bit_cast<std::uint64_t>(x);
        const auto k = ((bits + (1ULL << 51)) >> 52);
        const auto mantissa = bits - ((k - 1023) << 52);
        return {std::bit_cast<double>(mantissa), double(k) - 1023.};
    }
};

} // namespace radix::backend::math
