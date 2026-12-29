#include "rotation.hpp"
#include <limits>
#include "elementary/kernels/single/complex_rotation.hpp"
#include "elementary/refinement/narrow.hpp"
#include "core/backend/simd/features.hpp"

namespace radix::elementary::detail {
namespace rotation {

// Keep axes exact even when the other component overflows. Multiplying
// a signed zero by an infinite sinh or cosh would otherwise produce NaN.
template <ComplexOp K> RADIX_COLD RotationResult exceptional(Complex<double> z) noexcept {
    using enum ComplexOp;
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    if (!std::isfinite(y) || std::isnan(x)) {
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        if constexpr (exponential_rotation<K>) {
            if (std::isinf(x)) {
                if (x > 0.) return {{x, nan}, {}};
                return {{K == expm1 ? -1. : 0., std::copysign(0., y)}, {}};
            }
            return {{nan, y == 0. ? y : nan}, {}};
        }
        if constexpr (tangent<K>) {
            if (std::isinf(x)) return {tangent_value<K>(std::copysign(0., y), std::copysign(1., x)), {}};
            return {tangent_value<K>(y == 0. ? y : nan, nan), {}};
        }
        const double circular = y == 0. ? y : nan;
        const double hyper = (x == 0. || std::isinf(x)) ? x : nan;
        const double even = std::isinf(x) ? std::abs(x) : nan;
        const double odd = (x == 0. || y == 0.) ? std::copysign(0., x) * std::copysign(1., y) : nan;
        if constexpr (K == sinh) return {{hyper, circular}, {}};
        if constexpr (K == cosh) return {{even, odd}, {}};
        if constexpr (K == sin) return {{circular, hyper}, {}};
        if constexpr (K == cos) return {{even, -odd}, {}};
        return {{circular, hyper}, {even, -odd}};
    }
    if constexpr (tangent<K>) {
        if (y == 0.) return {tangent_value<K>(y, elementary::tanh(x)), {}};
        if (x == 0.) return {tangent_value<K>(elementary::tan(y), x), {}};
        return refine_products<K>(y, x);
    }
    if (y == 0.) {
        if constexpr (K == exp) return {{elementary::exp(x), y}, {}};
        if constexpr (K == exp2) return {{elementary::exp2(x), y}, {}};
        if constexpr (K == expm1) return {{elementary::expm1(x), y}, {}};
        if constexpr (K == sinh) return {{elementary::sinh(x), y}, {}};
        if constexpr (K == cosh) return {{elementary::cosh(x), y * std::copysign(1., x)}, {}};
        if constexpr (K == sin) return {{y, elementary::sinh(x)}, {}};
        if constexpr (K == cos) return {{elementary::cosh(x), -y * std::copysign(1., x)}, {}};
        return {{y, elementary::sinh(x)}, {elementary::cosh(x), -y * std::copysign(1., x)}};
    }
    if constexpr (!exponential_rotation<K>) {
        if (x == 0.) {
            const auto [s, c] = elementary::sincos(y);
            if constexpr (K == sinh) return {{c * x, s}, {}};
            if constexpr (K == cosh) return {{c, s * x}, {}};
            if constexpr (K == sin) return {{s, c * x}, {}};
            if constexpr (K == cos) return {{c, -s * x}, {}};
            return {{s, c * x}, {c, -s * x}};
        }
    }
    // At these exponents even the smallest nonzero binary64 direction
    // saturates. Keep the full phase for the signs of zeros and infinities.
    return refine_products<K>(y, std::copysign(K == exp2 ? 2200. : 1500., x));
}

template <ComplexOp K> RADIX_COLD SingleRotation retry_single(Complex<float> z) noexcept {
    const auto wide = rotation64<K>(Complex<double>(z));
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    const auto component = [&](ComplexOp op, double v, bool imag) {
        if (single_midpoint(v) && std::isfinite(y)) return float(refine_rotation(op, x, y, imag, v, true));
        return static_cast<float>(v);
    };
    const auto convert = [&](ComplexOp op, Complex<double> a) {
        return Complex<float>{component(op, a.real(), false), component(op, a.imag(), true)};
    };
    if constexpr (K == ComplexOp::sincos)
        return {convert(ComplexOp::sin, wide.first), convert(ComplexOp::cos, wide.second)};
    return {convert(K, wide.first), {}};
}

} // namespace rotation

template <ComplexOp K> SingleRotation rotation32(Complex<float> z) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return rotation::fused<K>(z);
#endif
    return rotation::single<K, backend::math::Portable>(z);
}

template <ComplexOp K> RotationResult rotation64(Complex<double> z) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return rotation::fused<K>(z);
#endif
    return rotation::scalar<K, backend::math::Portable>(z);
}

#define RADIX_ROTATIONS(op)                                                                                  \
    template RotationResult rotation::exceptional<ComplexOp::op>(Complex<double>) noexcept;                  \
    template SingleRotation rotation::retry_single<ComplexOp::op>(Complex<float>) noexcept;                  \
    template SingleRotation rotation32<ComplexOp::op>(Complex<float>) noexcept;                              \
    template RotationResult rotation64<ComplexOp::op>(Complex<double>) noexcept
RADIX_ROTATIONS(exp);
RADIX_ROTATIONS(exp2);
RADIX_ROTATIONS(expm1);
RADIX_ROTATIONS(sin);
RADIX_ROTATIONS(cos);
RADIX_ROTATIONS(sinh);
RADIX_ROTATIONS(cosh);
RADIX_ROTATIONS(tan);
RADIX_ROTATIONS(tanh);
RADIX_ROTATIONS(sincos);
#undef RADIX_ROTATIONS
} // namespace radix::elementary::detail
