#pragma once

#include <radix/linalg/factorization.hpp>

namespace radix::linalg::detail {

// A read-only view of the pivoted, power-of-two equilibrated LU factors.
// Reused by the first solve and all subsequent refinement steps.
struct Substitution {
    const Matrix<double>& lu;
    VectorView<std::size_t> permutation;
    VectorView<int> shifts;

    [[nodiscard]] Matrix<double> apply(MatrixView<double> rhs) const;
    [[nodiscard]] Matrix<double> inverse_panels() const;
    void check(MatrixView<double> rhs, Matrix<double>& x, const char* message) const;

private:
    bool retry(MatrixView<double> rhs, Matrix<double>& x, std::size_t column) const;
};

void refine(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x, const Substitution& system,
            bool inverse = false);

} // namespace radix::linalg::detail
