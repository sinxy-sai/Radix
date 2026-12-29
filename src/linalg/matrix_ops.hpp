#pragma once

#include "core/memory/matrix_access.hpp"
#include "core/backend/simd/features.hpp"
#include <radix/linalg/factorization.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace radix::linalg::detail {

using memory::detail::MatrixAccess;
#ifdef RADIX_HAS_FMA
namespace simd {
template <Real T> bool copy_finite256(MatrixView<T> src, double* out) noexcept;
template <Real T> bool prepare_lu256(MatrixView<T> src, double* out, double* work, double* peaks) noexcept;
bool weak_diagonal256(MatrixView<double> a, const double* peaks, const std::size_t* permutation);
double symmetric_off_diagonal256(MatrixView<double> a) noexcept;
} // namespace simd
#endif

struct Symmetry {
    double peak;
    bool diagonal;
};

// Both consumers validate finiteness while copying the square input.
inline double symmetric_off_diagonal(MatrixView<double> a) noexcept {
#ifdef RADIX_HAS_FMA
    if (a.rows() >= 12 && backend::use_fma()) return simd::symmetric_off_diagonal256(a);
#endif
    double peak = 0.;
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < i; ++j) {
            if (a(i, j) != a(j, i)) return -1.;
            peak = std::max(peak, std::abs(a(i, j)));
        }
    return peak;
}

inline Symmetry check_symmetry(MatrixView<double> a, const char* message = "expected a symmetric matrix") {
    const auto off = symmetric_off_diagonal(a);
    if (off < 0.) throw LinAlgError(message);
    auto peak = off;
    for (std::size_t i = 0; i < a.rows(); ++i) peak = std::max(peak, std::abs(a(i, i)));
    return {peak, off == 0.};
}

inline bool diagonal(MatrixView<double> a) noexcept {
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < i; ++j)
            if (a(i, j) != 0) return false;
        for (std::size_t j = i + 1; j < a.cols(); ++j)
            if (a(i, j) != 0) return false;
    }
    return true;
}

inline double finite_entry(double x) {
    if (!(std::abs(x) <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("expected finite matrix entries");
    return x;
}

template <Real T> Matrix<double> copy_finite(MatrixView<T> src) {
    auto dst = MatrixAccess::output<double>(src.rows(), src.cols());
#ifdef RADIX_HAS_FMA
    if (src.cols() >= 8 && src.rows() && backend::use_fma()) {
        if (!simd::copy_finite256(src, dst.data()))
            throw std::invalid_argument("expected finite matrix entries");
        return dst;
    }
#endif
    for (std::size_t i = 0; i < src.rows(); ++i)
        for (std::size_t j = 0; j < src.cols(); ++j) dst(i, j) = finite_entry(src(i, j));
    return dst;
}

template <Real T> Matrix<double> square_copy(MatrixView<T> src) {
    if (src.rows() != src.cols()) throw ShapeError("expected a square matrix");
    return copy_finite(src);
}

template <Real T> Matrix<T> cast_result(Matrix<double>&& values) {
    if constexpr (std::same_as<T, double>) return std::move(values);
    auto result = MatrixAccess::output<T>(values.rows(), values.cols());
    std::transform(values.span().begin(), values.span().end(), result.data(),
                   [](double x) { return static_cast<T>(x); });
    return result;
}

} // namespace radix::linalg::detail
