#pragma once

#include <radix/core/array.hpp>
#include <radix/core/reduction.hpp>
#include <radix/core/precision.hpp>
#include <radix/tensor/execute.hpp>
#include <radix/tensor/apply.hpp>

namespace radix {

template<class T>
void reduce_into(ArrayView<T> dst, ArrayView<const T> src, Reduction op, const ReductionPlan& plan);

template<class T>
[[nodiscard]] auto reduce(ArrayView<T> src, Reduction op, const std::optional<Axes>& axes = std::nullopt,
                          bool keepdims = false) {
    using V = std::remove_const_t<T>;
    static_assert(Scalar<V>);
    ReductionPlan plan(src.layout(), axes, keepdims);
    Array<V> result(plan.shape());
    reduce_into<V>(result.view(), src, op, plan);
    return result;
}

namespace tensor {

template<Real T>
[[nodiscard]] Complex<T> dot(ArrayView<const Complex<T>> a, ArrayView<const Complex<T>> b, bool conjugate = false);
template<Real T>
[[nodiscard]] Complex<T> dot(VectorView<Complex<T>> a, VectorView<Complex<T>> b, bool conjugate = false);

template<Real T>
void matmul(ArrayView<const Complex<T>> a, ArrayView<const Complex<T>> b, ArrayView<Complex<T>> dst);

}  // namespace tensor
}  // namespace radix
