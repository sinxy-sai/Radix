#pragma once

#include <radix/core/types.hpp>
#include <utility>

namespace radix::elementary::detail {
enum class ComplexOp { exp, exp2, expm1, sin, cos, sinh, cosh, sincos, tan, tanh };

template <ComplexOp Op>
inline constexpr bool exponential_rotation =
    Op == ComplexOp::exp || Op == ComplexOp::exp2 || Op == ComplexOp::expm1;
template <ComplexOp Op> inline constexpr bool tangent = Op == ComplexOp::tan || Op == ComplexOp::tanh;
template <ComplexOp Op>
inline constexpr bool imaginary_phase =
    exponential_rotation<Op> || Op == ComplexOp::sinh || Op == ComplexOp::cosh || Op == ComplexOp::tanh;

using RotationResult = std::pair<Complex<double>, Complex<double>>;
using SingleRotation = std::pair<Complex<float>, Complex<float>>;
template <ComplexOp K> SingleRotation rotation32(Complex<float> x) noexcept;
template <ComplexOp K> RotationResult rotation64(Complex<double> x) noexcept;
#ifdef RADIX_HAS_FMA
template <ComplexOp K>
std::size_t rotation256(const Complex<float>* x, Complex<float>* out, Complex<float>* second,
                        std::size_t count) noexcept;
template <ComplexOp K>
std::size_t rotation256(const Complex<double>* x, Complex<double>* out, Complex<double>* second,
                        std::size_t count) noexcept;
#endif

template <ComplexOp Op, class R> inline Complex<R> tangent_value(R circular, R hyper) noexcept {
    static_assert(tangent<Op>);
    return Op == ComplexOp::tanh ? Complex<R>{hyper, circular} : Complex<R>{circular, hyper};
}

template <ComplexOp Op, ComplexScalar T> std::pair<T, T> rotate(T x) noexcept {
    if constexpr (std::same_as<T, Complex<double>>)
        return rotation64<Op>(x);
    else
        return rotation32<Op>(x);
}

} // namespace radix::elementary::detail
