#pragma once

#include <cstddef>

namespace radix::linalg::detail {

// A rectangular row-major update C -= A B. The three regions can occupy
// disjoint rows or columns of one backing allocation.
struct Update {
    std::size_t rows, cols, depth;
    double* c;
    const double *a, *b;
    std::size_t ldc, lda, ldb;
};

using UpdateFn = void (*)(Update) noexcept;
UpdateFn update_kernel() noexcept;
#ifdef RADIX_HAS_AVX512
void update512(Update) noexcept;
#endif
#ifdef RADIX_HAS_FMA
void update256(Update) noexcept;
#endif

} // namespace radix::linalg::detail
