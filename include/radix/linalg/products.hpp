#pragma once

#include <radix/core/array.hpp>
#include <radix/core/matrix.hpp>

namespace radix::linalg {

// Best available register kernel. Small or exceptional inputs may use a fallback.
[[nodiscard]] const char* gemm_backend() noexcept;

// Real vectors. Empty reductions return +0. Dot requires equal lengths.
template <Real T> [[nodiscard]] T sum(VectorView<T> x);
template <Real T> [[nodiscard]] T mean(VectorView<T> x);
template <Real T> [[nodiscard]] T dot(VectorView<T> a, VectorView<T> b);
template <Real T> [[nodiscard]] T norm(VectorView<T> x) noexcept;

// dot is bilinear. vdot conjugates the first operand only.
template <ComplexScalar T> [[nodiscard]] T dot(VectorView<T> a, VectorView<T> b);
template <ComplexScalar T> [[nodiscard]] T vdot(VectorView<T> a, VectorView<T> b);

// Matrix-vector, vector-matrix and matrix-matrix products. No conjugation or broadcasting.
template <Scalar T> [[nodiscard]] Buffer<T> matvec(MatrixView<T> a, VectorView<T> x);
template <Scalar T> [[nodiscard]] Buffer<T> vecmat(VectorView<T> x, MatrixView<T> a);
template <Scalar T> [[nodiscard]] Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b);

// Preallocated row-major results. The destination must have exactly the
// required length and be disjoint from both input storage spans.
template <Scalar T> void matvec_into(MatrixView<T> a, VectorView<T> x, std::span<T> out);
template <Scalar T> void vecmat_into(VectorView<T> x, MatrixView<T> a, std::span<T> out);
template <Scalar T> void matmul_into(MatrixView<T> a, MatrixView<T> b, std::span<T> out);

// Signed-stride input views. Reductions flatten in logical row order.
template <Real T> [[nodiscard]] T sum(const ArrayView<const T>& x);
template <Real T> [[nodiscard]] T mean(const ArrayView<const T>& x);
template <Real T> [[nodiscard]] T norm(const ArrayView<const T>& x);
template <Scalar T> [[nodiscard]] T dot(const ArrayView<const T>& a, const ArrayView<const T>& b);
template <ComplexScalar T> [[nodiscard]] T vdot(const ArrayView<const T>& a, const ArrayView<const T>& b);
template <Scalar T> [[nodiscard]] Array<T> matvec(const ArrayView<const T>& a, const ArrayView<const T>& b);
template <Scalar T> [[nodiscard]] Array<T> vecmat(const ArrayView<const T>& x, const ArrayView<const T>& a);
template <Scalar T> [[nodiscard]] Array<T> matmul(const ArrayView<const T>& a, const ArrayView<const T>& b);
template <Scalar T>
void matvec_into(const ArrayView<const T>& a, const ArrayView<const T>& b, std::span<T> out);
template <Scalar T>
void vecmat_into(const ArrayView<const T>& x, const ArrayView<const T>& a, std::span<T> out);
template <Scalar T>
void matmul_into(const ArrayView<const T>& a, const ArrayView<const T>& b, std::span<T> out);

} // namespace radix::linalg
