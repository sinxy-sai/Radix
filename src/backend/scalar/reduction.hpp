#pragma once

#include <radix/core/traits.hpp>
#include <cmath>

namespace radix::backend::scalar {

// A binary64 accumulator holds exact products of finite binary32 operands.
// For binary64 operands FMA recovers the rounded product's residual.
// Reassociation or fast-math would invalidate the correction.
template<Real T>
class Accumulator {
    using Wide = typename NumericTraits<T>::accumulator_type;

public:
    void add(Wide value) noexcept {
        const Wide next = total_ + value;
        if (std::isfinite(next)) {
            correction_ += std::abs(total_) >= std::abs(value)
                ? (total_ - next) + value
                : (value - next) + total_;
        }
        total_ = next;
    }

    void add_product(T a, T b) noexcept {
        const Wide product = static_cast<Wide>(a) * b;
        add(product);
        if constexpr (NumericTraits<T>::needs_product_residual) {
            if (std::isfinite(product)) correction_ += std::fma(a, b, -product);
        }
    }
    [[nodiscard]] T value() const noexcept { return static_cast<T>(total_ + correction_); }

private:
    Wide total_{};
    Wide correction_{};
};

}  // namespace radix::backend::scalar
