#pragma once

#include "accumulator.hpp"

namespace radix::numeric {

// Nonnegative squares make it possible to bound the root using the
// absolute error in the sum, including tiny terms lost on rescaling.
template <Real T, bool Fused = false>
[[nodiscard]] inline std::optional<T> rounded_root(const Accumulator<double>& squares, std::size_t count,
                                                   int exponent = 0) noexcept {
    const auto [hi, lo] = squares.normalized();
    if (!(hi >= 0x1p-800 && hi <= 0x1p880) || count >= (std::uint64_t{1} << 50)) return std::nullopt;
    const auto r = std::sqrt(hi);
    // Rounding in the low-part sum and any subnormal losses from
    // products, scaling and merging are covered by these two terms.
    const double error = 4 * squares.lost() + 0x1p-1000;
    if constexpr (std::same_as<T, float>) {
        const auto radius = (std::abs(lo) + error) / r + 0x1p-50 * r;
        const auto a = static_cast<float>(r - radius), b = static_cast<float>(r + radius);
        if (a == b) return a;
    } else {
        // hi - r*r is exact by Sterbenz after rounding the product.
        // The true midpoint is r^2 +/- r*gap + gap^2/4. In the range
        // above 2^-98*hi covers gap^2/4 and all arithmetic on residuals
        // of order u*hi, including the final threshold comparison.
        double residual;
        if constexpr (Fused) {
            residual = std::fma(-r, r, hi) + lo;
        } else {
            const double p = r * r;
            residual = (hi - p) + (lo - product_error(r, r, p));
        }
        const auto bits = std::bit_cast<std::uint64_t>(r);
        const auto adjacent = std::bit_cast<double>(residual < 0 ? bits - 1 : bits + 1);
        const double half = r * std::abs(adjacent - r);
        const double margin = error + 0x1p-98 * hi;
        double result;
        if (std::abs(residual) + margin < half)
            result = r;
        else if (std::abs(residual) > half + margin && std::abs(residual) + margin < 2 * half)
            result = adjacent;
        else
            return std::nullopt;
        if (!exponent) return result;
        result = std::scalbn(result, exponent);
        if (result > std::numeric_limits<double>::min() && radix::detail::is_finite(result)) return result;
    }
    return std::nullopt;
}

template <Real T, class Load> RADIX_COLD T exact_norm(std::size_t count, const Load& load) noexcept {
    ExactSum<T> squares;
    for (std::size_t i = 0; i < count; ++i) {
        const T x = load(i);
        if (std::isinf(x)) return std::numeric_limits<T>::infinity();
        squares.product(x, x);
    }
    return squares.root();
}

// Binary32 squares are exact in binary64. Even a serial sum
// needs at most 63 roundings. Include sqrt and both endpoints.
template <class Load> inline float short_norm(std::size_t count, const Load& load) noexcept {
    const auto square = [&](std::size_t i) {
        const double x = load(i);
        return x * x;
    };
    double a = square(0), b = square(1);
    std::size_t i = 2;
    for (; i + 1 < count; i += 2) {
        a += square(i);
        b += square(i + 1);
    }
    if (i < count) a += square(i);
    const double root = std::sqrt(a + b);
    const auto lo = static_cast<float>(root * (1. - 0x1p-45));
    const auto hi = static_cast<float>(root * (1. + 0x1p-45));
    if (lo == hi) return lo;
    return exact_norm<float>(count, load);
}

template <Real T, class Load> T norm(std::size_t count, const Load& load) noexcept {
    if (count < 2) return count ? std::abs(load(0)) : T{};
    if constexpr (std::same_as<T, float>) {
        if (count <= 64) return short_norm(count, load);
    } else if (count == 2) {
        return exact_hypot(load(0), load(1));
    }
    Accumulator<double> squares;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = load(i);
        squares.product(x, x);
    }
    if (auto r = rounded_root<T>(squares, count)) return *r;
    return exact_norm<T>(count, load);
}

} // namespace radix::numeric
