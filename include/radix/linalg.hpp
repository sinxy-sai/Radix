#pragma once

#include <radix/core/matrix.hpp>

namespace radix::linalg {

// Real vectors. Empty reductions return +0. Dot requires equal lengths.
template<Real T> [[nodiscard]] T sum(VectorView<T> x);
template<Real T> [[nodiscard]] T dot(VectorView<T> a, VectorView<T> b);
template<Real T> [[nodiscard]] T norm(VectorView<T> x) noexcept;

// A(m,k) x(k) -> y(m) and A(m,k) B(k,n) -> C(m,n). No broadcasting.
template<Real T> [[nodiscard]] Buffer<T> matvec(MatrixView<T> a, VectorView<T> x);
template<Real T> [[nodiscard]] Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b);

}  // namespace radix::linalg
