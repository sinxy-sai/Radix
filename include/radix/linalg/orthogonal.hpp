#pragma once

#include <radix/core/matrix.hpp>
#include <optional>

namespace radix::linalg {

// Economy decompositions. For m-by-n input, k = min(m,n). Orthogonal
// columns and rows are returned only for the k-dimensional inner axis.
template <Real T> struct QRResult {
    Matrix<T> q; // m by k
    Matrix<T> r; // k by n
};

template <Real T> struct SVDResult {
    Matrix<T> u;  // m by k
    Buffer<T> s;  // descending, nonnegative
    Matrix<T> vt; // k by n
};

// Real, exactly symmetric input. Eigenvectors are columns, in the
// same ascending order as the eigenvalues. All multiplicities are kept.
template <Real T> struct EigenResult {
    Buffer<T> values;
    Matrix<T> vectors;
};

template <Real T> [[nodiscard]] EigenResult<T> eigh(MatrixView<T> a);
template <Real T> [[nodiscard]] Buffer<T> eigvalsh(MatrixView<T> a);
template <Real T> [[nodiscard]] QRResult<T> qr(MatrixView<T> a);
template <Real T> [[nodiscard]] SVDResult<T> svd(MatrixView<T> a);
template <Real T> [[nodiscard]] Buffer<T> svdvals(MatrixView<T> a);

// Only s[i] > rcond * s[0] contribute. The default is
// max(m, n) * epsilon(T). The cutoff must be finite and nonnegative.
template <Real T> [[nodiscard]] std::size_t matrix_rank(MatrixView<T> a, std::optional<double> rcond = {});
template <Real T> [[nodiscard]] Matrix<T> pinv(MatrixView<T> a, std::optional<double> rcond = {});

template <Real T, class Solution> struct LeastSquaresResult {
    Solution x;
    // Squared residuals, one per right-hand side for an overdetermined
    // system with full column rank. Empty in every other case.
    Buffer<T> residuals;
    std::size_t rank;
    Buffer<T> singular_values;
};

// Minimum-norm least squares with a vector or matrix right-hand side.
template <Real T>
[[nodiscard]] LeastSquaresResult<T, Buffer<T>> lstsq(MatrixView<T> a, VectorView<T> b,
                                                     std::optional<double> rcond = {});
template <Real T>
[[nodiscard]] LeastSquaresResult<T, Matrix<T>> lstsq(MatrixView<T> a, MatrixView<T> b,
                                                     std::optional<double> rcond = {});

} // namespace radix::linalg
