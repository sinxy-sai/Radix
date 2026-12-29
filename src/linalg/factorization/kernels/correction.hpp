#pragma once

#include <radix/core/matrix.hpp>

namespace radix::linalg::detail {

// Each low word is rounded at most this many times inside a panel,
// then once per subsequent panel. The error certificate uses the same size.
inline constexpr std::size_t residual_panel = 32;

struct Correction {
    MatrixView<double> a, x, rhs;
    double* residual;
    double* norms;
    double bias{};
    // Absolute loss before the final rounding of a residual.
    double* loss{};
    bool exact_product_tails{};
};

using CorrectionFn = void (*)(const Correction&, std::size_t);

#ifdef RADIX_HAS_FMA
void correct256(const Correction&, std::size_t);
#endif
#ifdef RADIX_HAS_AVX512
inline constexpr std::size_t wide_residual = 32;
void correct_wide512(const Correction&, std::size_t);
void correct512(const Correction&, std::size_t);
#endif

} // namespace radix::linalg::detail
