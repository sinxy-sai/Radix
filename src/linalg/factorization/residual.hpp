#pragma once

#include "core/backend/simd/features.hpp"
#include "linalg/kernels/dispatch.hpp"
#include <algorithm>

namespace radix::linalg::detail {

inline Accumulator<double> dot_terms(VectorView<double> a, VectorView<double> x, bool simd) {
#ifdef RADIX_HAS_FMA
    if (simd && a.size() >= 4) return detail::simd::dot<double>(a, x);
#else
    (void)simd;
#endif
    Accumulator<double> sum;
    for (std::size_t i = 0; i < a.size(); ++i) sum.product(a[i], x[i]);
    return sum;
}

// Include the right-hand side in the compensated sum. Rounding A*x to a
// double first would lose the correction on every row that already rounds
// to b. Cholesky also needs the sign of a nearly cancelled diagonal.
template <bool Correction = false>
double residual(double rhs, VectorView<double> a, VectorView<double> x, bool simd, double* loss = nullptr) {
    auto sum = dot_terms(a, x, simd);
    sum.add(-rhs);
    if constexpr (Correction)
        if (auto value = sum.correction(a.size() + 1)) {
            if (loss) *loss = std::max(*loss, 4 * sum.lost());
            return -*value;
        }
    return -sum.finish(a.size() + 1, [&](std::size_t i) {
        return i < a.size() ? std::pair{a[i], x[i]} : std::pair{-rhs, 1.0};
    });
}

} // namespace radix::linalg::detail
