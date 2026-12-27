#pragma once

#include "linalg/matrix_ops.hpp"
#include <radix/linalg/orthogonal.hpp>
#include <vector>

namespace radix::linalg::detail {

// Keep the scale out of the stored singular value. A matrix of finite
// entries can have a singular value above the largest finite double, even
// though its inverse and the requested solution are representable.
struct Singular {
    double value{};
    int exponent{};

    [[nodiscard]] double scaled() const noexcept { return exponent ? std::scalbn(value, exponent) : value; }
    [[nodiscard]] double divide(double x, int shift = 0) const noexcept {
        if (shift == exponent) return x / value;
        int e = 0;
        const auto m = std::frexp(x, &e);
        return std::scalbn(m / value, e + shift - exponent);
    }
};

struct Spectrum {
    Matrix<double> u, vt;
    std::vector<Singular> singular;

    [[nodiscard]] std::size_t rank(double rcond) const noexcept;
    template <Real T> [[nodiscard]] Buffer<T> values() const {
        Buffer<T> s(singular.size());
        for (std::size_t i = 0; i < s.size(); ++i) s[i] = static_cast<T>(singular[i].scaled());
        return s;
    }
};

template <Real T> double cutoff(MatrixView<T> a, std::optional<double> rcond) {
    const auto threshold =
        rcond.value_or(double(std::max(a.rows(), a.cols())) * std::numeric_limits<T>::epsilon());
    if (!(threshold >= 0 && std::isfinite(threshold)))
        throw std::invalid_argument("rcond must be finite and nonnegative");
    return threshold;
}

// For a small number of right-hand sides the bidiagonal solver applies
// both sequences of rotations without materializing singular vectors.
// Fallback leaves x empty and returns the regular decomposition.
struct SolveRequest {
    const Matrix<double>& rhs;
    double cutoff;
    bool wide;
    std::optional<Matrix<double>> x;
};

template <Real T> Spectrum decompose(MatrixView<T> a, bool vectors, SolveRequest* solve = nullptr);
Spectrum two_columns(MatrixView<double> columns, bool vectors);

struct Householder;
std::optional<Spectrum> bidiagonal(MatrixView<double> columns, std::size_t height, const Householder* factor,
                                   bool vectors, SolveRequest* solve);

} // namespace radix::linalg::detail
