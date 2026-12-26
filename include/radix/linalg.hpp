#pragma once

#include <radix/core/matrix.hpp>
#include <radix/core/array.hpp>
#include <radix/core/execution.hpp>

namespace radix::linalg {

// Maximum participants per operation, including the caller. Set
// RADIX_NUM_THREADS before the first parallel operation to override it.
using execution::thread_limit;

// Best available register kernel. Small or exceptional inputs may use a fallback.
[[nodiscard]] const char* gemm_backend() noexcept;

// Real vectors. Empty reductions return +0. Dot requires equal lengths.
template<Real T> [[nodiscard]] T sum(VectorView<T> x);
template<Real T> [[nodiscard]] T dot(VectorView<T> a, VectorView<T> b);
template<Real T> [[nodiscard]] T norm(VectorView<T> x) noexcept;

// A(m,k) x(k) -> y(m) and A(m,k) B(k,n) -> C(m,n). No broadcasting.
template<Real T> [[nodiscard]] Buffer<T> matvec(MatrixView<T> a, VectorView<T> x);
template<Real T> [[nodiscard]] Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b);

// Signed-stride input views. Inner products flatten in logical row order.
template<Real T> [[nodiscard]] T dot(ArrayView<const T> a, ArrayView<const T> b);
template<Real T> [[nodiscard]] Array<T> matvec(ArrayView<const T> a, ArrayView<const T> b);
template<Real T> [[nodiscard]] Array<T> matmul(ArrayView<const T> a, ArrayView<const T> b);

}  // namespace radix::linalg
