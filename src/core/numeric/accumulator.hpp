#pragma once

#include "exact.hpp"
#include "compensated.hpp"
#include <radix/core/traits.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <optional>

namespace radix::numeric {

// Replay only the ambiguous output, including finite terms whose product
// overflows or underflows. The unit is the square of the smallest subnormal.
template <Real T, class Terms> RADIX_COLD T exact(std::size_t count, const Terms& terms) {
    ExactSum<T> sum;
    for (std::size_t i = 0; i < count; ++i) {
        const auto [x, y] = terms(i);
        sum.product(x, y);
    }
    return sum.rounded();
}

template <Real T, class Load> RADIX_COLD T exact_mean(std::size_t count, const Load& load) {
    ExactSum<T> sum, divisor;
    for (std::size_t i = 0; i < count; ++i) sum.product(load(i), T{1});
    divisor.repeat(T{1}, T{1}, count);
    return sum.divided_by(divisor);
}

// TwoSum captures the exact residual of each finite addition. Track the
// residuals lost when updating the correction to detect uncertain rounding.
template <Real T> class Accumulator {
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

    // Norm only. The exponent change is nonpositive. The root test
    // covers subnormal losses on scaling using its absolute error floor.
    void rescale(int exponent) noexcept {
        if (exponent) {
            hi_ = std::scalbn(hi_, exponent);
            lo_ = std::scalbn(lo_, exponent);
            lost_ = std::scalbn(lost_, exponent);
        }
    }

    [[nodiscard]] double approximate() const noexcept { return hi_ + lo_; }

    // Iterative refinement needs a direction with a bounded error. Avoid
    // replaying every nearly cancelling row for the last bit of a correction.
    [[nodiscard]] std::optional<double> correction(std::size_t count) const noexcept {
        const auto value = approximate();
        if (!retry_ && count < (std::uint64_t{1} << 50) && radix::detail::is_finite(value) &&
            4 * lost_ <= std::abs(value) * 0x1p-34)
            return value;
        return std::nullopt;
    }

    // Normalize the high and low words without discarding the residual.
    [[nodiscard]] Split<double> normalized() const noexcept { return numeric::sum(hi_, lo_); }
    [[nodiscard]] double lost() const noexcept { return lost_; }

    // Test the division on the sum's original scale. The FMA recovers the
    // residual of q*n, so rounding the intermediate sum cannot choose the
    // wrong side of a midpoint. The guard covers rounding in the test itself.
    [[nodiscard]] std::optional<T> certified_mean(std::size_t count) const noexcept {
        if (!count) return std::numeric_limits<T>::quiet_NaN();
        if (retry_ || count >= (std::uint64_t{1} << 50)) return std::nullopt;
        const auto value = normalized();
        if (!radix::detail::is_finite(value.hi)) return std::nullopt;
        const double n = static_cast<double>(count);
        const double estimate = value.hi / n;
        if (!lost_) {
            if constexpr (std::same_as<T, double>) {
                // A power of two preserves both neighbors and the tie rule
                // as long as the quotient stays above the normal boundary.
                if (!value.lo || (std::has_single_bit(count) &&
                                  std::abs(estimate) > std::numeric_limits<double>::min()))
                    return estimate;
            } else if (!value.lo && std::has_single_bit(count)) {
                // Every binary32 sum is a multiple of 2^-149. The power
                // of two division is exact in the wider type.
                return static_cast<T>(estimate);
            }
        }
        if (!value.hi && !value.lo && !lost_) return T{};
        const auto test = [&](T q) {
            const T mag = std::abs(q);
            if (!mag || !radix::detail::is_finite(mag)) return false;
            using U = radix::detail::RealWord<T>;
            const T previous = std::bit_cast<T>(U(radix::detail::magnitude_bits(q) - 1));
            const double limit = 0.5 * (double(mag) - previous) * n;
            const double r = std::fma(-double(q), n, value.hi);
            const double error = 4 * lost_ + 0x1p-1068 + (std::abs(r) + std::abs(value.lo) + limit) * 0x1p-49;
            return std::abs(r + value.lo) + error < limit;
        };
        if (test(static_cast<T>(estimate))) return static_cast<T>(estimate);
        if (value.lo) {
            const double correction = (std::fma(-estimate, n, value.hi) + value.lo) / n;
            const T fixed = static_cast<T>(estimate + correction);
            if (test(fixed)) return fixed;
        }
        return std::nullopt;
    }

    template <class Load> T finish_mean(std::size_t count, const Load& load) const {
        if (auto value = certified_mean(count)) return *value;
        return exact_mean<T>(count, load);
    }

    // The device reviewer can batch all unresolved components without
    // speculatively reading their terms. Keep a single rounding test.
    [[nodiscard]] std::optional<T> certified(std::size_t count) const {
        const auto value = numeric::sum(hi_, lo_);
        const T rounded = static_cast<T>(value.hi);
        if (!retry_ && radix::detail::is_finite(rounded)) {
            // The high word is already the nearest binary64 number to the
            // exact pair. Only a narrowing conversion risks double rounding.
            if (lost_ == 0 && (std::same_as<T, double> || value.lo == 0)) return rounded;
            // Use the smaller adjacent gap at powers of two. The factor
            // four covers rounding of the absolute error sum and its bound
            // for fewer than 2^50 terms (at most two corrections per term).
            if (rounded != 0 && count < (std::uint64_t{1} << 50)) {
                const T magnitude = std::abs(rounded);
                using UInt = radix::detail::RealWord<T>;
                const T previous = std::bit_cast<T>(UInt(radix::detail::magnitude_bits(rounded) - 1));
                const double half = 0.5 * (static_cast<double>(magnitude) - previous);
                const double distance = std::abs(value.hi - rounded) + std::abs(value.lo);
                if (distance + 4 * lost_ < half) return rounded;
            }
        }
        return std::nullopt;
    }

    template <class Terms> T finish(std::size_t count, const Terms& terms) const {
        if (auto rounded = certified(count)) return *rounded;
        const auto value = numeric::sum(hi_, lo_);
        // A bound can straddle a midpoint even when no bits were lost.
        // Replay the scalar compensation before paying for integer arithmetic.
        if (bounded_ && !retry_ && radix::detail::is_finite(value.hi)) {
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

template <Real T, class Terms> T products(std::size_t n, const Terms& terms) {
    Accumulator<T> sum;
    for (std::size_t i = 0; i < n; ++i) {
        const auto [a, b] = terms(i);
        sum.product(a, b);
    }
    return sum.finish(n, terms);
}

} // namespace radix::numeric
