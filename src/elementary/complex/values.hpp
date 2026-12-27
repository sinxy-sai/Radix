#pragma once

#include "scaling.hpp"
#include <radix/elementary.hpp>
#include <radix/core/traits.hpp>
#include "elementary/kernels/complex_root.hpp"

#include <numbers>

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
template <ComplexOp K> RotationResult rotation64(Complex<double> x) noexcept;
#ifdef RADIX_HAS_FMA
template <ComplexOp K>
std::size_t rotation256(const Complex<double>* x, Complex<double>* out, Complex<double>* second,
                        std::size_t count) noexcept;
#endif

inline constexpr double exp2_phase_limit = 0x1p20;

std::pair<Complex<double>, Complex<double>> scaled_rotation(ComplexOp op, double scale, double sine,
                                                            double cosine) noexcept;

Complex<double> scaled_exp2(Complex<double> z, double sine, double cosine) noexcept;

inline Complex<double> correct_phase(double y, double phase, double sine, double cosine) noexcept {
    if (y == 0) return {1., y};
    const double tail = std::fma(y, std::numbers::ln2, -phase) + y * ln2_tail;
    return {std::fma(-tail, sine, cosine), std::fma(tail, cosine, sine)};
}

template <ComplexOp Op, ComplexScalar T> double phase_argument(T z) noexcept {
    if constexpr (Op == ComplexOp::exp2) {
        const double y = z.imag();
        return std::abs(y) < exp2_phase_limit ? y * std::numbers::ln2 : 0.;
    }
    return imaginary_phase<Op> ? z.imag() : z.real();
}

template <ComplexScalar T, class Fn> T wide_unary(T z, const Fn& fn) noexcept {
    return static_cast<T>(fn(Complex<double>(z)));
}

template <ComplexOp Op, class R> inline Complex<R> tangent_value(R circular, R hyper) noexcept {
    static_assert(tangent<Op>);
    return Op == ComplexOp::tanh ? Complex<R>{hyper, circular} : Complex<R>{circular, hyper};
}

template <ComplexOp Op, ComplexScalar T> T nonfinite_tangent(T z) noexcept {
    return wide_unary(z, [](auto a) { return Op == ComplexOp::tanh ? std::tanh(a) : std::tan(a); });
}

// In the regular range, a pair of real rotations supplies all components.
// Preserve the platform's infinity/NaN rules away from this range.
template <ComplexOp Op, ComplexScalar T>
std::pair<T, T> compose(T x, double sine, double cosine, double value, double extra) noexcept {
    using R = typename T::value_type;
    const double phase = phase_argument<Op>(x);
    const double scale = imaginary_phase<Op> ? x.real() : x.imag();
    if constexpr (Op == ComplexOp::exp2) {
        const double y = x.imag();
        if (!(std::abs(y) < exp2_phase_limit && (std::abs(y) >= 0x1p-960 || y == 0) && scale >= -1022. &&
              scale <= 1023.))
            return {static_cast<T>(scaled_exp2(Complex<double>(x), sine, cosine)), {}};
        const auto unit = correct_phase(y, phase, sine, cosine);
        return {T(R(value * unit.real()), R(value * unit.imag())), {}};
    }
    if constexpr (tangent<Op>) {
        if (!radix::detail::is_finite(phase) || !radix::detail::is_finite(scale))
            return {nonfinite_tangent<Op>(x), {}};
        // Here both arguments are binary32. Beyond 60 the circular
        // component is smaller than half the least subnormal.
        const double sc = sine * cosine;
        if (std::abs(scale) > 60.)
            return {tangent_value<Op>(R(std::copysign(0., sc)), R(std::copysign(1., scale))), {}};
        const double d = std::fma(value, value, cosine * cosine);
        return {tangent_value<Op>(R(sc / d), R(value * extra / d)), {}};
    }
    if (!(std::abs(scale) <= 700. && radix::detail::is_finite(phase))) {
        if (radix::detail::is_finite(scale) && radix::detail::is_finite(phase)) {
            const auto [a, b] = scaled_rotation(Op, scale, sine, cosine);
            return {static_cast<T>(a), static_cast<T>(b)};
        }
        if constexpr (Op == ComplexOp::exp) return {std::exp(x), {}};
        if constexpr (Op == ComplexOp::expm1) return {std::exp(x) - R(1), {}};
        if constexpr (Op == ComplexOp::sinh) return {std::sinh(x), {}};
        if constexpr (Op == ComplexOp::cosh) return {std::cosh(x), {}};
        if constexpr (Op == ComplexOp::sin) return {std::sin(x), {}};
        if constexpr (Op == ComplexOp::cos) return {std::cos(x), {}};
        return {std::sin(x), std::cos(x)};
    }
    if constexpr (Op == ComplexOp::exp) return {T(R(value * cosine), R(value * sine)), {}};
    if constexpr (Op == ComplexOp::expm1) {
        double real, bound;
        if (std::abs(scale) <= .5 && cosine > .75) {
            const double s = elementary::sin(phase * .5);
            const double t = elementary::expm1(scale);
            real = std::fma(t, cosine, -2 * s * s);
            bound = std::abs(t);
        } else {
            real = std::fma(value, cosine, -1.);
            bound = 1.;
        }
        // Even a binary64 intermediate can lose the entire binary32
        // component when x is close to -log(cos(y)).
        if constexpr (std::same_as<R, float>)
            if (std::abs(real) < bound * 0x1p-12)
                return {static_cast<T>(rotation64<Op>(Complex<double>(x)).first), {}};
        return {T(R(real), R(value * sine)), {}};
    }
    if constexpr (Op == ComplexOp::sinh) return {T(R(cosine * value), R(sine * extra)), {}};
    if constexpr (Op == ComplexOp::cosh) return {T(R(cosine * extra), R(sine * value)), {}};
    const T s(R(sine * extra), R(cosine * value));
    const T c(R(cosine * extra), R(-sine * value));
    if constexpr (Op == ComplexOp::cos) return {c, {}};
    if constexpr (Op == ComplexOp::sin) return {s, {}};
    return {s, c};
}

template <ComplexOp Op, ComplexScalar T> std::pair<T, T> rotate_plain(T x) noexcept {
    const double phase = phase_argument<Op>(x), scale = imaginary_phase<Op> ? x.real() : x.imag();
    const auto [s, c] = elementary::sincos(phase);
    if constexpr (Op == ComplexOp::exp2)
        return compose<Op>(x, s, c, elementary::exp2(scale), 0.);
    else if constexpr (exponential_rotation<Op>)
        return compose<Op>(x, s, c, elementary::exp(scale), 0.);
    else
        return compose<Op>(x, s, c, elementary::sinh(scale), elementary::cosh(scale));
}

template <ComplexOp Op, ComplexScalar T> std::pair<T, T> rotate(T x) noexcept {
    if constexpr (std::same_as<T, Complex<double>>)
        return rotation64<Op>(x);
    else
        return rotate_plain<Op>(x);
}

struct ScalarRootOps {
    static double root(double x) noexcept { return std::sqrt(x); }
    static double residual(double a, double b, double p) noexcept { return std::fma(a, b, -p); }
    static double difference(double x, double a, double b) noexcept { return std::fma(-a, b, x); }
    static double madd(double a, double b, double c) noexcept { return std::fma(a, b, c); }
};

template <ComplexScalar T> T complex_sqrt(T z) noexcept {
    using R = typename T::value_type;
    const auto x = z.real(), y = z.imag();
    if (y == 0 && !std::isnan(x)) {
        const R root = elementary::sqrt(std::abs(x));
        return x < 0 ? T{R{}, std::copysign(root, y)} : T{root, y};
    }
    const double a = std::abs(x), b = std::abs(y);
    if (a <= 0x1p480 && b >= 0x1p-480 && b <= 0x1p480) {
        const auto [t, u] = root_parts<R, ScalarRootOps>(a, b);
        return x < 0 ? T{R(u), std::copysign(R(t), y)} : T{R(t), std::copysign(R(u), y)};
    }
    if constexpr (std::same_as<R, float>) {
        const auto v = std::sqrt(Complex<double>(z));
        return {static_cast<R>(v.real()), static_cast<R>(v.imag())};
    }
    return std::sqrt(z);
}

} // namespace radix::elementary::detail
