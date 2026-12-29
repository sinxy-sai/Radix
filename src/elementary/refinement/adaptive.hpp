#pragma once

#include "core/backend/operations.hpp"
#include <cstddef>
#include <optional>

namespace radix::elementary::detail {

enum class ComplexOp;

struct AdaptiveResult {
    double value;
    std::size_t bits;
};

// Nonnegative numerator and positive denominator with tiny quotient.
[[nodiscard]] double tiny_ratio(double n, double d) noexcept;

[[nodiscard]] std::optional<double> wide_trig(backend::Op op, double y, double x = 1.) noexcept;
// A rotation product too close to a rounding boundary for two words.
[[nodiscard]] double refine_rotation(ComplexOp op, double scale, double phase,
                                      bool imag, double estimate, bool single) noexcept;
// The caller has established a finite, nonzero radius or phase.
[[nodiscard]] double exact_log_component(backend::Op op, double x, double y,
                                         bool phase, bool single) noexcept;
// Componentwise enclosure for complex powers near cancellation.
[[nodiscard]] std::optional<Complex<double>> wide_complex_power(
    double x, double y, double a, double b, bool single) noexcept;
// Magnitude of Im atan(x+iy) with a small log1p increment, y > 0.
[[nodiscard]] double exact_atan_imag(double x, double y) noexcept;
// Real part of exp(x+iy)-1 near cancellation, |x| <= 1 and |y| <= 1.5.
[[nodiscard]] std::optional<double> wide_expm1_real(double x, double y) noexcept;
// Nonzero phase and positive cosine, when subtracting one loses the result.
[[nodiscard]] double exact_expm1_real(double x, double y) noexcept;
[[nodiscard]] std::optional<double> wide_positive(backend::Op op, double x, double y = 1.) noexcept;
// For powers, x is the absolute base. The caller restores the sign.
[[nodiscard]] AdaptiveResult adaptive_positive(backend::Op op, double x, double y = 1.,
                                               std::size_t bits = 128) noexcept;
[[nodiscard]] double exact_positive(backend::Op op, double x, double y = 1.) noexcept;

// Magnitude only, after domain checks, tiny arguments and saturation.
template<Real T>
[[nodiscard]] T adaptive_hyperbolic(backend::Op op, double x) noexcept;

// Finite, interior inputs after axis and domain checks. atan2 uses y,x.
// sinpi and cospi take a reduced fractional turn with |y| <= 1/4.
// Tests can start with fewer bits to exercise repeated refinements.
[[nodiscard]] AdaptiveResult adaptive_trig(backend::Op op, double y, double x = 1.,
                                           std::size_t bits = 128) noexcept;
[[nodiscard]] inline double exact_trig(backend::Op op, double y, double x = 1.) noexcept {
    if (const auto v = wide_trig(op, y, x)) return *v;
    return adaptive_trig(op, y, x).value;
}

}  // namespace radix::elementary::detail
