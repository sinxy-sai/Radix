#pragma once
#include <radix/linalg/factorization.hpp>
#include "core/numeric/compensated.hpp"
#include <cstdint>
#include <mutex>
#include <optional>

namespace radix::linalg {
// Balancing changes the pivots. Keep the compensated determinant of
// those factors separate and pay for it only on the first query.
struct LUFactor::Balanced {
    struct Product {
        numeric::Split<double> mantissa;
        std::int64_t exponent{};
        std::optional<double> exact;
        bool near_midpoint() const noexcept;
        double value() const noexcept;
        std::pair<int, double> logarithm() const noexcept;
    };
    const std::optional<Product>& get(const LUFactor& factor);

private:
    static std::optional<Product> evaluate(const LUFactor& factor);
    std::once_flag once;
    std::optional<Product> product;
};
} // namespace radix::linalg
