#pragma once

#include "kernels.hpp"
#include <radix/core/matrix.hpp>

namespace radix::linalg::detail {

// Similarities act on rows of the transposed eigenvector matrix. A
// zero-sized matrix selects the eigenvalues-only implementation.
void diagonalize_pair(double& a, double b, double& d, Givens& step);
void diagonalize(std::span<double> diagonal, std::span<double> off, Matrix<double>& rows,
                 const OrthogonalKernels& kernels);

} // namespace radix::linalg::detail
