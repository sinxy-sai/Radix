#pragma once

#include "backend/operations.hpp"
#include <cstddef>
#include <optional>

namespace radix::elementary::detail {

struct AdaptiveResult {
    double value;
    std::size_t bits;
};

// Nonnegative numerator and positive denominator with tiny quotient.
[[nodiscard]] double tiny_ratio(double n, double d) noexcept;

[[nodiscard]] std::optional<double> wide_trig(backend::Op op, double y, double x = 1.) noexcept;
[[nodiscard]] std::optional<double> wide_positive(backend::Op op, double x, double y = 1.) noexcept;
// For powers, x is the absolute base. The caller restores the sign.
[[nodiscard]] AdaptiveResult adaptive_positive(backend::Op op, double x, double y = 1.,
                                               std::size_t bits = 128) noexcept;
[[nodiscard]] double exact_positive(backend::Op op, double x, double y = 1.) noexcept;

// Finite, interior inputs after axis and domain checks. atan2 uses y,x.
// Tests can start with fewer bits to exercise repeated refinements.
[[nodiscard]] AdaptiveResult adaptive_trig(backend::Op op, double y, double x = 1.,
                                           std::size_t bits = 128) noexcept;
[[nodiscard]] inline double exact_trig(backend::Op op, double y, double x = 1.) noexcept {
    if (const auto v = wide_trig(op, y, x)) return *v;
    return adaptive_trig(op, y, x).value;
}

}  // namespace radix::elementary::detail
