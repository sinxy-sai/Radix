#include "refinement.hpp"
#include <cmath>
#include <utility>

namespace radix::linalg::detail {
namespace {
// Multiplying by a binary power is exact unless the result underflows
// or overflows. Keep the original coordinates in either case.
bool scale(double v, double factor, double& result) {
    result = v * factor;
    return !v || (radix::detail::is_finite(result) && std::abs(result) >= 0x1p-1022);
}

bool equilibrate(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x, const Substitution& system,
                 bool inverse) {
    const auto n = a.rows(), cols = x.cols();
    auto m = MatrixAccess::output<double>(n, n);
    auto scaled = MatrixAccess::output<double>(n, cols);
    // The LU factors already represent M = D A. Scale the right-hand
    // side to D b. For an inverse use M^-1 = A^-1 D^-1 instead.
    for (std::size_t i = 0; i < n; ++i) {
        const auto d = std::scalbn(1., system.shifts[i]);
        for (std::size_t j = 0; j < n; ++j) m(i, j) = a(i, j) * d;
        if (inverse) {
            const auto t = 1. / d;
            for (std::size_t j = 0; j < n; ++j)
                if (!scale(x(j, i), t, scaled(j, i))) return false;
        } else {
            for (std::size_t j = 0; j < cols; ++j)
                if (!scale(rhs(i, j), d, scaled(i, j))) return false;
        }
    }
    const Substitution balanced{system.lu, system.permutation, {}};
    if (!inverse) {
        refine_standard(m.view(), scaled.view(), x, balanced, false);
        return true;
    }
    refine_standard(m.view(), rhs, scaled, balanced, true);
    for (std::size_t j = 0; j < n; ++j) {
        const auto d = std::scalbn(1., system.shifts[j]);
        for (std::size_t i = 0; i < n; ++i) {
            auto& v = scaled(i, j);
            if (!scale(v, d, v)) return false;
        }
    }
    x = std::move(scaled);
    return true;
}
} // namespace

void refine(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x, const Substitution& system,
            bool inverse) {
    if (system.graded) {
        if (!inverse && refinement::certify_solve(a, rhs, x, system)) return;
        if (equilibrate(a, rhs, x, system, inverse)) return;
    }
    const Substitution plain{system.lu, system.permutation, system.shifts};
    refine_standard(a, rhs, x, plain, inverse);
}
} // namespace radix::linalg::detail
