#pragma once

#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>
#include <radix/core/program.hpp>

namespace radix::tensor::detail {

// The graph and immediate Python entry select the same public vector
// kernels. Dispatch once per batch, including for component outputs.
template <ComplexScalar T>
void complex_step(Operation op, VectorView<T> x, VectorView<T> y, std::span<T> out) {
    switch (op) {
        case Operation::negate:
            return arithmetic::negate_into<T>(x, out);
        case Operation::conj:
            return arithmetic::conj_into<T>(x, out);
        case Operation::add:
            return arithmetic::add_into<T>(x, y, out);
        case Operation::subtract:
            return arithmetic::subtract_into<T>(x, y, out);
        case Operation::multiply:
            return arithmetic::multiply_into<T>(x, y, out);
        case Operation::divide:
            return arithmetic::divide_into<T>(x, y, out);
        case Operation::sqrt:
            return elementary::sqrt_into<T>(x, out);
        case Operation::exp:
            return elementary::exp_into<T>(x, out);
        case Operation::exp2:
            return elementary::exp2_into<T>(x, out);
        case Operation::expm1:
            return elementary::expm1_into<T>(x, out);
        case Operation::log:
            return elementary::log_into<T>(x, out);
        case Operation::log2:
            return elementary::log2_into<T>(x, out);
        case Operation::log10:
            return elementary::log10_into<T>(x, out);
        case Operation::log1p:
            return elementary::log1p_into<T>(x, out);
        case Operation::sin:
            return elementary::sin_into<T>(x, out);
        case Operation::cos:
            return elementary::cos_into<T>(x, out);
        case Operation::tan:
            return elementary::tan_into<T>(x, out);
        case Operation::asin:
            return elementary::asin_into<T>(x, out);
        case Operation::acos:
            return elementary::acos_into<T>(x, out);
        case Operation::atan:
            return elementary::atan_into<T>(x, out);
        case Operation::sinh:
            return elementary::sinh_into<T>(x, out);
        case Operation::cosh:
            return elementary::cosh_into<T>(x, out);
        case Operation::tanh:
            return elementary::tanh_into<T>(x, out);
        case Operation::asinh:
            return elementary::asinh_into<T>(x, out);
        case Operation::acosh:
            return elementary::acosh_into<T>(x, out);
        case Operation::atanh:
            return elementary::atanh_into<T>(x, out);
        case Operation::pow:
            return elementary::pow_into<T>(x, y, out);
        default:
            throw ShapeError("invalid complex operation");
    }
}

template <ComplexScalar T>
void complex_component(Operation op, VectorView<T> x, std::span<typename T::value_type> out) {
    switch (op) {
        case Operation::real:
            return arithmetic::real_into<T>(x, out);
        case Operation::imag:
            return arithmetic::imag_into<T>(x, out);
        case Operation::magnitude:
            return elementary::magnitude_into<T>(x, out);
        case Operation::angle:
            return elementary::angle_into<T>(x, out);
        default:
            throw ShapeError("invalid complex component");
    }
}

} // namespace radix::tensor::detail
