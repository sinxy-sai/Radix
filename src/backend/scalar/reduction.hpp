#pragma once

#include <radix/core/types.hpp>
#include <cmath>

namespace radix::backend::scalar {

// A binary64 accumulator holds exact products of finite binary32 operands.
// For binary64 operands FMA recovers the rounded product's residual.
// Reassociation or fast-math would invalidate the correction.
template<Real T>
class Accumulator {
public:
    void add(double value) noexcept {
        const double next = total_ + value;
        if (std::isfinite(next)) {
            correction_ += std::abs(total_) >= std::abs(value)
                ? (total_ - next) + value
                : (value - next) + total_;
        }
        total_ = next;
    }

    void add_product(T a, T b) noexcept {
        const double product = static_cast<double>(a) * b;
        add(product);
        if constexpr (std::same_as<T, double>) {
            if (std::isfinite(product)) correction_ += std::fma(a, b, -product);
        }
    }
    [[nodiscard]] T value() const noexcept { return static_cast<T>(total_ + correction_); }

private:
    double total_{};
    double correction_{};
};

}  // namespace radix::backend::scalar
