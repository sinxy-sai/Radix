#pragma once
#include <radix/core/matrix.hpp>
#include <optional>
#include <span>
#include "core/numeric/compensated.hpp"

namespace radix::linalg::detail {
struct TridiagonalRow {
    numeric::Split<double> left, right, forward, inverse, center;
    double scale;
    int shift;
};

using SweepFn = bool (*)(std::span<const TridiagonalRow>, MatrixView<double>, Matrix<double>&, std::size_t,
                         std::size_t);
#ifdef RADIX_HAS_FMA
bool sweep256(std::span<const TridiagonalRow>, MatrixView<double>, Matrix<double>&, std::size_t, std::size_t);
#endif
#ifdef RADIX_HAS_AVX512
bool sweep512(std::span<const TridiagonalRow>, MatrixView<double>, Matrix<double>&, std::size_t, std::size_t);
#endif

bool strong_tridiagonal(MatrixView<double> a) noexcept;
bool factor_tridiagonal(Matrix<double>& packed) noexcept;
std::optional<Matrix<double>> solve_tridiagonal(MatrixView<double> a,
                                                std::optional<MatrixView<double>> rhs = {});
} // namespace radix::linalg::detail
