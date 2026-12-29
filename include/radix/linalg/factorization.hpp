#pragma once

#include <radix/core/matrix.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

namespace radix::linalg {

namespace detail {
struct ExactFactor;
}

class LinAlgError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Partial pivoting in binary64. Owns a snapshot for residual correction.
// All queries and solves are read-only, including concurrent calls.
class LUFactor {
public:
    template <Real T> explicit LUFactor(MatrixView<T> a);

    [[nodiscard]] std::size_t size() const noexcept { return packed_.rows(); }
    [[nodiscard]] bool singular() const noexcept { return !parity_ && size(); }

    // A[permutation(), :] = lower() * upper(). The permutation is zero-based.
    [[nodiscard]] VectorView<std::size_t> permutation() const& noexcept { return permutation_.span(); }
    VectorView<std::size_t> permutation() const&& = delete;
    [[nodiscard]] Matrix<double> lower() const;
    [[nodiscard]] Matrix<double> upper() const;

    // The result has the shape and precision of the right-hand side.
    template <Real T> [[nodiscard]] Buffer<T> solve(VectorView<T> rhs) const;
    template <Real T> [[nodiscard]] Matrix<T> solve(MatrixView<T> rhs) const;
    template <Real T = double> [[nodiscard]] Matrix<T> inverse() const;
    [[nodiscard]] double det() const;
    [[nodiscard]] std::pair<int, double> slogdet() const;

private:
    Matrix<double> original_, packed_;
    Buffer<std::size_t> permutation_;
    Buffer<int> shifts_;
    std::shared_ptr<const detail::ExactFactor> exact_;
    int parity_{1};
    bool diagonal_{}, tridiagonal_{};
    struct Balanced;
    std::shared_ptr<Balanced> balanced_;

    void factor(Buffer<double>& peaks);
};

template <Real T> [[nodiscard]] LUFactor lu_factor(MatrixView<T> a) {
    return LUFactor(a);
}
template <Real T> [[nodiscard]] Buffer<T> solve(MatrixView<T> a, VectorView<T> rhs) {
    return LUFactor(a).solve(rhs);
}
template <Real T> [[nodiscard]] Matrix<T> solve(MatrixView<T> a, MatrixView<T> rhs) {
    return LUFactor(a).solve(rhs);
}
template <Real T> [[nodiscard]] Matrix<T> inv(MatrixView<T> a) {
    return LUFactor(a).inverse<T>();
}
template <Real T> [[nodiscard]] double det(MatrixView<T> a) {
    return LUFactor(a).det();
}
template <Real T> [[nodiscard]] std::pair<int, double> slogdet(MatrixView<T> a) {
    return LUFactor(a).slogdet();
}

// The input must be finite, symmetric and positive definite. Returns the
// lower triangular L in A = L * transpose(L), with positive diagonal.
template <Real T> [[nodiscard]] Matrix<T> cholesky(MatrixView<T> a);

} // namespace radix::linalg
