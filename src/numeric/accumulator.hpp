#pragma once

#include "arithmetic/dyadic.hpp"
#include "numeric/compensated.hpp"
#include <radix/core/traits.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <optional>

namespace radix::numeric {

// Replay only the ambiguous output, including finite terms whose product
// overflows or underflows. The unit is the square of the smallest subnormal.
template<Real T, class Terms>
RADIX_COLD T exact(std::size_t count, const Terms& terms) {
    using arithmetic::BigInt;
    using arithmetic::detail::Dyadic;
    using arithmetic::detail::power_of_two;
    constexpr int scale = 2 * (NumericTraits<T>::digits - std::numeric_limits<T>::min_exponent);
    BigInt total;
    double special = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto [x, y] = terms(i);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            special += static_cast<double>(x) * y;
            continue;
        }
        if (x == 0 || y == 0 || special != 0) continue;
        const Dyadic a(std::abs(x)), b(std::abs(y));
        const int u = std::countr_zero(a.mantissa), v = std::countr_zero(b.mantissa);
        const int shift = scale + a.exponent + b.exponent + u + v;
        const auto magnitude = BigInt(a.mantissa >> u) * (b.mantissa >> v) * power_of_two(shift);
        total = std::signbit(x) == std::signbit(y) ? total + magnitude : total - magnitude;
    }
    if (special != 0) return static_cast<T>(special);
    if (total.negative()) return -arithmetic::detail::nearest<T>(-total, scale);
    return arithmetic::detail::nearest<T>(total, scale);
}

// TwoSum captures the exact residual of each finite addition. Track the
// residuals lost when updating the correction to detect uncertain rounding.
template<Real T>
class Accumulator {
    using Wide = typename NumericTraits<T>::accumulator_type;
    Wide hi_{}, lo_{}, lost_{};
    bool retry_{}, bounded_{};

    void correct(double residual) noexcept {
        const auto next = numeric::sum(lo_, residual);
        lo_ = next.hi;
        lost_ += std::abs(next.lo);
    }

public:
    void add(double value) noexcept {
        const auto next = numeric::sum(hi_, value);
        hi_ = next.hi;
        correct(next.lo);
    }

    void product(T a, T b) noexcept {
        const double p = static_cast<double>(a) * b;
        add(p);
        if constexpr (NumericTraits<T>::needs_product_residual) {
            // Below 2^-969 the low bits of a 106-bit product may lie below
            // the binary64 subnormal grid, even when p itself is normal.
            if (std::abs(p) < 0x1p-969 && a != 0 && b != 0) retry_ = true;
            correct(std::fma(a, b, -p));
        }
    }

    void merge(const Accumulator& part) noexcept {
        add(part.hi_);
        correct(part.lo_);
        lost_ += part.lost_;
        retry_ |= part.retry_;
        bounded_ |= part.bounded_;
    }

    // The SIMD kernel supplies an absolute bound on all discarded low bits.
    static Accumulator bounded(double hi, double lo, double error) noexcept {
        Accumulator value;
        value.hi_ = hi;
        value.lo_ = lo;
        value.lost_ = error;
        value.bounded_ = error != 0;
        return value;
    }

    // Norm only. The exponent change is nonpositive and no rounding
    // decision is based on the scaled accumulator's error estimate.
    void rescale(int exponent) noexcept {
        if (exponent) {
            hi_ = std::scalbn(hi_, exponent);
            lo_ = std::scalbn(lo_, exponent);
            lost_ = std::scalbn(lost_, exponent);
        }
    }

    [[nodiscard]] double approximate() const noexcept { return hi_ + lo_; }

    // The device reviewer can batch all unresolved components without
    // speculatively reading their terms. Keep a single rounding test.
    [[nodiscard]] std::optional<T> certified(std::size_t count) const {
        const auto value = numeric::sum(hi_, lo_);
        const T rounded = static_cast<T>(value.hi);
        if (!retry_ && std::isfinite(rounded)) {
            if (lost_ == 0 && value.lo == 0) return rounded;
            // Use the smaller adjacent gap at powers of two. The factor
            // four covers rounding of the absolute error sum and its bound
            // for fewer than 2^50 terms (at most two corrections per term).
            if (rounded != 0 && count < (std::uint64_t{1} << 50)) {
                const T magnitude = std::abs(rounded);
                using UInt = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
                const T previous = std::bit_cast<T>(UInt(std::bit_cast<UInt>(magnitude) - 1));
                const double half = 0.5 * (static_cast<double>(magnitude) - previous);
                const double distance = std::abs(value.hi - rounded) + std::abs(value.lo);
                if (distance + 4 * lost_ < half) return rounded;
            }
        }
        return std::nullopt;
    }

    template<class Terms>
    T finish(std::size_t count, const Terms& terms) const {
        if (auto rounded = certified(count)) return *rounded;
        const auto value = numeric::sum(hi_,lo_);
        // A bound can straddle a midpoint even when no bits were lost.
        // Replay the scalar compensation before paying for integer arithmetic.
        if (bounded_ && !retry_ && std::isfinite(value.hi)) {
            Accumulator replay;
            for (std::size_t i = 0; i < count; ++i) {
                const auto [a, b] = terms(i);
                replay.product(a, b);
            }
            return replay.finish(count, terms);
        }
        return exact<T>(count, terms);
    }
};

template<Real T, class Terms>
T products(std::size_t n, const Terms& terms) {
    Accumulator<T> sum;
    for (std::size_t i = 0; i < n; ++i) {
        const auto [a, b] = terms(i);
        sum.product(a, b);
    }
    return sum.finish(n, terms);
}

}  // namespace radix::numeric
