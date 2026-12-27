#pragma once
#include <radix/tensor.hpp>
#include <radix/core/workspace.hpp>
#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>
#include "complex_steps.hpp"

namespace radix::tensor {

namespace {
template<Real T>
void step(Operation op, VectorView<T> x, VectorView<T> y, std::span<T> z, VectorView<T> third = {}) {
    switch (op) {
        case Operation::abs: return arithmetic::abs_into<T>(x, z);
        case Operation::trunc: return arithmetic::trunc_into<T>(x, z);
        case Operation::floor: return arithmetic::floor_into<T>(x, z);
        case Operation::ceil: return arithmetic::ceil_into<T>(x, z);
        case Operation::round: return arithmetic::round_into<T>(x, z);
        case Operation::negate: return arithmetic::negate_into<T>(x, z);
        case Operation::rint: return arithmetic::rint_into<T>(x, z);
        case Operation::add: return arithmetic::add_into<T>(x, y, z);
        case Operation::subtract: return arithmetic::subtract_into<T>(x, y, z);
        case Operation::multiply: return arithmetic::multiply_into<T>(x, y, z);
        case Operation::divide: return arithmetic::divide_into<T>(x, y, z);
        case Operation::fmod: return arithmetic::fmod_into<T>(x, y, z);
        case Operation::copysign: return arithmetic::copysign_into<T>(x, y, z);
        case Operation::minimum: return arithmetic::minimum_into<T>(x, y, z);
        case Operation::maximum: return arithmetic::maximum_into<T>(x, y, z);
        case Operation::fmin: return arithmetic::fmin_into<T>(x, y, z);
        case Operation::fmax: return arithmetic::fmax_into<T>(x, y, z);
        case Operation::nextafter: return arithmetic::nextafter_into<T>(x, y, z);
        case Operation::ieee_remainder: return arithmetic::ieee_remainder_into<T>(x, y, z);
        case Operation::floor_divide: return arithmetic::floor_divide_into<T>(x, y, z);
        case Operation::remainder: return arithmetic::remainder_into<T>(x, y, z);
        case Operation::multiply_add: return arithmetic::multiply_add_into<T>(x, y, third, z);
        case Operation::fma: return arithmetic::fma_into<T>(x, y, third, z);
        case Operation::clip: return arithmetic::clip_into<T>(x, y, third, z);
        case Operation::sqrt: return elementary::sqrt_into<T>(x, z);
        case Operation::exp: return elementary::exp_into<T>(x, z);
        case Operation::expm1: return elementary::expm1_into<T>(x, z);
        case Operation::exp2: return elementary::exp2_into<T>(x, z);
        case Operation::log: return elementary::log_into<T>(x, z);
        case Operation::log1p: return elementary::log1p_into<T>(x, z);
        case Operation::log2: return elementary::log2_into<T>(x, z);
        case Operation::log10: return elementary::log10_into<T>(x, z);
        case Operation::sin: return elementary::sin_into<T>(x, z);
        case Operation::cos: return elementary::cos_into<T>(x, z);
        case Operation::tan: return elementary::tan_into<T>(x, z);
        case Operation::asin: return elementary::asin_into<T>(x, z);
        case Operation::acos: return elementary::acos_into<T>(x, z);
        case Operation::atan: return elementary::atan_into<T>(x, z);
        case Operation::sinh: return elementary::sinh_into<T>(x, z);
        case Operation::cosh: return elementary::cosh_into<T>(x, z);
        case Operation::tanh: return elementary::tanh_into<T>(x, z);
        case Operation::asinh: return elementary::asinh_into<T>(x, z);
        case Operation::acosh: return elementary::acosh_into<T>(x, z);
        case Operation::atanh: return elementary::atanh_into<T>(x, z);
        case Operation::cbrt: return elementary::cbrt_into<T>(x, z);
        case Operation::sinpi: return elementary::sinpi_into<T>(x, z);
        case Operation::cospi: return elementary::cospi_into<T>(x, z);
        case Operation::pow: return elementary::pow_into<T>(x, y, z);
        case Operation::atan2: return elementary::atan2_into<T>(x, y, z);
        case Operation::hypot: return elementary::hypot_into<T>(x, y, z);
        case Operation::conj:
            if (x.data() != z.data()) std::copy(x.begin(), x.end(), z.begin());
            return;
        default: break;
    }
    for (std::size_t i=0; i<z.size(); ++i) {
        const T a=x[i];
        switch (op) {
            case Operation::mantissa: z[i]=elementary::frexp(a).first; break;
            case Operation::fractional: z[i]=elementary::modf(a).first; break;
            case Operation::integral: z[i]=elementary::modf(a).second; break;
            default: throw std::invalid_argument("unsupported real operation");
        }
    }
}

template<ComplexScalar T>
void step(Operation op, VectorView<T> x, VectorView<T> y, std::span<T> dst, VectorView<T>) {
    detail::complex_step(op, x, y, dst);
}
}  // namespace
}  // namespace radix::tensor
