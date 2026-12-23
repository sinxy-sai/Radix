#pragma once

#include <radix/core/matrix.hpp>

namespace radix::linalg {

// Real reductions use binary64 compensated accumulation and return T.
template<Real T> [[nodiscard]] T sum(VectorView<T> x) noexcept;
template<Real T> [[nodiscard]] T dot(VectorView<T> a, VectorView<T> b);
template<Real T> [[nodiscard]] T norm(VectorView<T> x) noexcept;
template<Real T> [[nodiscard]] Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b);

}  // namespace radix::linalg
