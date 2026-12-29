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

// A diagonal block of LU and the matching right-hand side rows.
// The caller supplies a whole number of SIMD vectors per row.
struct Diagonal {
    std::size_t rows, cols;
    double* x;
    const double* lu;
    std::size_t stride, n;
    bool upper;
};
using DiagonalFn = void (*)(Diagonal) noexcept;

using UpdateFn = void (*)(Update) noexcept;
UpdateFn update_kernel() noexcept;
#ifdef RADIX_HAS_AVX512
void diagonal512(Diagonal) noexcept;
void update512(Update) noexcept;
#endif
#ifdef RADIX_HAS_FMA
void diagonal256(Diagonal) noexcept;
void update256(Update) noexcept;
#endif

} // namespace radix::linalg::detail
