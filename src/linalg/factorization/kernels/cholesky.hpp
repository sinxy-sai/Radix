#pragma once

#include <cstddef>

namespace radix::linalg::detail {

// The lower and upper triangles hold the computed factor and its
// transpose. Each update writes the next contiguous row of the transpose.
#ifdef RADIX_HAS_FMA
std::size_t cholesky_row(double* data, std::size_t n, std::size_t row, double bias);
#endif

} // namespace radix::linalg::detail
