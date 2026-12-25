#pragma once

#include <radix/core/array.hpp>
#include <radix/core/reduction.hpp>
#include <radix/core/precision.hpp>
#include <string_view>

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

enum class Operation { add, subtract, multiply, divide, negate, sqrt, exp, log, sin, cos, conj };

struct Instruction {
    Operation op;
    std::size_t left, right;
};

// Inputs occupy [0, inputs); subsequent registers are assigned in program order.
class Program {
public:
    Program(std::size_t inputs, std::vector<Instruction> code);
    [[nodiscard]] const std::vector<Instruction>& code() const noexcept { return code_; }
    [[nodiscard]] std::size_t inputs() const noexcept { return inputs_; }
    [[nodiscard]] bool multiply_add() const noexcept;
private:
    std::size_t inputs_;
    std::vector<Instruction> code_;
};

template<Scalar T>
void evaluate(const Program&, std::span<const ArrayView<const T>> inputs, ArrayView<T> output);

template<Real T>
[[nodiscard]] Complex<T> dot(VectorView<Complex<T>> a, VectorView<Complex<T>> b, bool conjugate = false);

template<Real T>
void matmul(ArrayView<const Complex<T>> a, ArrayView<const Complex<T>> b, ArrayView<Complex<T>> dst);

}  // namespace tensor
}  // namespace radix
