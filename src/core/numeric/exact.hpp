#pragma once

#include <radix/core/types.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace radix::numeric {

// Fixed-point sum of at most SIZE_MAX products. The unit is the square of
// the smallest subnormal. With scale = digits - min_exponent a finite
// operand is strictly less than 2^(max_exponent + scale) in subnormal units.
// Separate unsigned totals avoid propagating a borrow through leading zeros.
template <Real T> class ExactSum {
    using Limits = std::numeric_limits<T>;
    static constexpr unsigned scale = Limits::digits - Limits::min_exponent;
    static constexpr unsigned bits =
        2 * (Limits::max_exponent + scale) + std::numeric_limits<std::size_t>::digits;
    using Words = std::array<std::uint64_t, (bits + 63) / 64>;

public:
    void product(T x, T y) noexcept { add(x, y, 0); }
    void repeat(T x, T y, std::size_t count) noexcept;
    [[nodiscard]] T rounded() const noexcept;
    // Like frexp, with the exponent kept separate until after rounding.
    // Tiny minors and overflowing products still have a finite significand.
    // The optional tail supplies another significand on the same scale.
    [[nodiscard]] T normalized(int& exponent, T* tail = nullptr) const noexcept;
    // Divide two unrounded sums. The divisor must be finite and positive.
    [[nodiscard]] T divided_by(const ExactSum& divisor) const noexcept;
    // For sums of finite products. A nonzero residual can lie below
    // the smallest representable subnormal, even in binary64.
    [[nodiscard]] int finite_sign() const noexcept {
        for (auto i = positive_.size(); i--;) {
            if (positive_[i] != negative_[i]) return positive_[i] > negative_[i] ? 1 : -1;
        }
        return 0;
    }
    // Only for sums of squares. Classify infinity before NaN at the caller.
    [[nodiscard]] T root() const noexcept;

private:
    [[nodiscard]] int magnitude(Words& result, bool& negative) const noexcept;
    void add(T x, T y, unsigned shift) noexcept;
    static void accumulate(Words& dst, unsigned i, std::uint64_t word) noexcept;
    Words positive_{}, negative_{};
    T special_{};
};

// Round a*b+c*d for finite inputs without reserving storage for
// arbitrarily many summands. The two products may overflow or underflow.
template <Real T> [[nodiscard]] T rounded_pair(T a, T b, T c, T d) noexcept;

// Finite inputs with a nonzero numerator and non-axial denominator.
// The caller resolves signed zeros for the remaining cases.
template <Real T> [[nodiscard]] Complex<T> rounded_division(Complex<T>, Complex<T>) noexcept;

// Same integer midpoint test as ExactSum<double>::root(), specialized
// for two squares with bounded relative alignment.
[[nodiscard]] double exact_hypot(double x, double y) noexcept;
#ifdef RADIX_HAS_FMA
[[nodiscard]] double fused_hypot(double x, double y) noexcept;
#endif

extern template class ExactSum<float>;
extern template class ExactSum<double>;

} // namespace radix::numeric
