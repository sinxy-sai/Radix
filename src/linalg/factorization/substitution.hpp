#pragma once

#include <radix/linalg/factorization.hpp>
#include <algorithm>

namespace radix::linalg::detail {

// A read-only view of the pivoted, power-of-two equilibrated LU factors.
// Reused by the first solve and all subsequent refinement steps.
struct Substitution {
    const Matrix<double>& lu;
    VectorView<std::size_t> permutation;
    VectorView<int> shifts;
    bool graded{};
    // An empty span means both A and the right-hand side have already
    // been normalized. No shift is applied when reusing the factors.
    [[nodiscard]] int row_shift(std::size_t i) const noexcept { return shifts.empty() ? 0 : shifts[i]; }

    // Identity entries are scaled before substitution on an inverse panel.
    [[nodiscard]] bool can_form_identity() const noexcept {
        return std::none_of(shifts.begin(), shifts.end(), [](int e) { return e > 1023; });
    }
    [[nodiscard]] Matrix<double> apply(MatrixView<double> rhs) const;
    [[nodiscard]] Matrix<double> inverse_panels() const;
    void check(MatrixView<double> rhs, Matrix<double>& x, const char* message) const;

private:
    bool retry(MatrixView<double> rhs, Matrix<double>& x, std::size_t column) const;
};

void refine(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x, const Substitution& system,
            bool inverse = false);

} // namespace radix::linalg::detail
