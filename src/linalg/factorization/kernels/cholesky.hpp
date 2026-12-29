#pragma once

#include <cstddef>

namespace radix::linalg::detail {

// Return the number of complete columns of L. An interrupted
// panel is discarded by computing the rest from the input matrix.
#ifdef RADIX_HAS_FMA
std::size_t cholesky256(double* data, std::size_t n, double peak);
#endif
#ifdef RADIX_HAS_AVX512
std::size_t cholesky512(double* data, std::size_t n, double peak);
#endif

} // namespace radix::linalg::detail
