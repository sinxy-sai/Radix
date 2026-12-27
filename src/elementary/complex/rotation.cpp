#include "scaling.hpp"
#include "elementary/kernels/complex_rotation.hpp"
#include "elementary/refinement/power_refine.hpp"
#include "elementary/refinement/reduction.hpp"

namespace radix::elementary::detail {
namespace rotation {

using Pair = Split<double>;
using Ops = math::Portable;
using backend::tables::exp_hi;
using backend::tables::exp_lo;

static Pair negate(Pair x) noexcept {
    return {-x.hi, -x.lo};
}

template <ComplexOp K> Parts<double> phase_parts(double y) noexcept {
    const double a = std::abs(y);
    ReducedAngle angle;
    if constexpr (K == ComplexOp::exp2)
        angle = a > 1 ? fixed_point_ln2(a) : ReducedAngle{0, argument<K, Ops>(a)};
    else
        angle = a > 1 ? fixed_point_reduce(a) : reduce_angle(a);
    auto s = refine<Ops>(Series::sine, angle.remainder);
    auto c = refine<Ops>(Series::cosine, angle.remainder);
    if (angle.quadrant & 1) {
        std::swap(s, c);
        c = negate(c);
    }
    if (angle.quadrant & 2) {
        s = negate(s);
        c = negate(c);
    }
    if (y < 0.) s = negate(s);
    return {s, c};
}

template <Op Func> Pair refined_scale(double x) noexcept {
    int k;
    const auto m = refinement::exp_significand<Func, Ops>(x, 1., k);
    const auto f = binary_scale(k);
    return {m.hi * f, m.lo * f};
}

static double real_minus_one(Pair p, int shift, Parts<double> trig, double x, double y) noexcept {
    if (std::abs(x) <= 1. && trig.cosine.hi > .5) {
        if (std::abs(y) < 0x1p-180) {
            // In this branch trig.sine has a separate exponent.
            if (std::abs(x) > 0x1p-240) return elementary::expm1(x);
            return exact_expm1_real(x, y);
        }
        // Near one, form expm1(x)*cos(y) + (cos(y)-1). The latter
        // difference is -sin(y)^2 / (1+cos(y)).
        const auto d = math::quotient<Ops>(math::multiply<Ops>(trig.sine, trig.sine),
                                           refinement::add(trig.cosine, {1., 0.}));
        const auto value =
            refinement::add(math::multiply<Ops>(trig.cosine, refined_scale<Op::expm1>(x)), negate(d));
        if (std::abs(value.hi) < 0x1p-28 * std::abs(x)) return exact_expm1_real(x, y);
        return value.hi;
    }
    if (!p.hi) return -1.;
    const int e = std::ilogb(p.hi) + shift;
    if (e < -55) return -1.;
    if (e > 120) return rescale(p, shift);
    const auto value = refinement::add({std::ldexp(p.hi, shift), std::ldexp(p.lo, shift)}, {-1., 0.});
    return std::abs(value.hi) < 0x1p-28 ? exact_expm1_real(x, y) : value.hi;
}

template <ComplexOp K> RADIX_COLD RotationResult refine_products(double y, double x) noexcept {
    int shift = 0, sine_shift = 0, sinh_shift = 0;
    Parts<double> trig;
    if (std::abs(y) < 0x1p-180) {
        // The omitted correction to sin(y)/y is below 2^-360.
        trig = {argument<K, Ops>(std::frexp(y, &sine_shift)), {1., 0.}};
    } else {
        trig = phase_parts<K>(y);
    }
    if constexpr (tangent<K>) {
        if (std::abs(x) > 40.) {
            // The correction to 4*sin(y)*cos(y)*exp(-2*|x|) is below
            // 2^-113 relative. Apply the exponent after the products.
            const auto p = math::multiply<Ops>(trig.sine, trig.cosine);
            double t = std::copysign(0., p.hi);
            if (std::abs(x) <= 380.) {
                const auto e = refinement::exp_significand<Op::exp, Ops>(-2. * std::abs(x), 1., shift);
                t = rescale(math::multiply<Ops>(p, e), shift + 2 + sine_shift);
            }
            return {tangent_value<K>(t, std::copysign(1., x)), {}};
        }
    }
    Scale<double> scale;
    if constexpr (exponential_rotation<K>) {
        constexpr auto op = K == ComplexOp::exp2 ? Op::exp2 : Op::exp;
        scale = {refinement::exp_significand<op, Ops>(x, 1., shift), {}};
    } else if (std::abs(x) > 40.) {
        // exp(-|x|) contributes less than 2^-115 relative to exp(|x|).
        const auto m = refinement::exp_significand<Op::exp, Ops>(std::abs(x), 1., shift);
        --shift;
        scale = {x < 0. ? negate(m) : m, m};
    } else if (std::abs(x) < 0x1p-180) {
        scale = {{std::frexp(x, &sinh_shift), 0.}, {1., 0.}};
    } else {
        const auto m = refined_scale<Op::expm1>(std::abs(x));
        const auto sh = math::from_expm1<Op::sinh, Ops>(m);
        scale = {x < 0. ? negate(sh) : sh, math::from_expm1<Op::cosh, Ops>(m)};
    }
    if constexpr (tangent<K>) {
        // For |x| < 2^-180, sinh(x) has a separate exponent and its
        // square does not affect the denominator at this precision.
        const auto [circular, hyper] = tangent_parts<Ops>(trig, scale, sinh_shift != 0);
        return {tangent_value<K>(rescale(circular, sine_shift), rescale(hyper, sinh_shift)), {}};
    }
    double v[4]{};
    combine<K>(
        trig, scale,
        [&](int i, Pair a, Pair b, int extra) {
            const auto p = math::multiply<Ops>(a, b);
            if constexpr (K == ComplexOp::expm1) {
                if (i == 0) {
                    v[i] = real_minus_one(p, shift, trig, x, y);
                    return;
                }
            }
            v[i] = rescale(p, shift + extra);
        },
        sine_shift, sinh_shift);
    return {{v[0], v[1]}, {v[2], v[3]}};
}

template <ComplexOp K> Scale<double> factors(double x) noexcept {
    if constexpr (exponential_rotation<K>) {
        const double code = x * exp_steps<K> + math::rounding_bias;
        const double n = code - math::rounding_bias;
        const auto i = std::bit_cast<std::uint64_t>(code) & 31;
        return amplitude<K, Ops>(x, n, exp_hi[i], exp_lo[i], binary_scale(static_cast<int>(n) >> 5));
    } else {
        const double a = std::abs(x);
        if (a > 8.) {
            const auto f = factors<ComplexOp::exp>(a).first;
            const auto inv = math::quotient<Ops>(Pair{1., 0.}, f);
            const auto h = refinement::add(f, inv);
            const auto s = refinement::add(f, negate(inv));
            const double half = std::copysign(.5, x);
            return {{s.hi * half, s.lo * half}, {h.hi * .5, h.lo * .5}};
        }
        const double code = a * 32. + math::rounding_bias;
        const auto i = std::bit_cast<std::uint64_t>(code) & 511;
        const auto r = a - (code - math::rounding_bias) * (1. / 32);
        const auto* p = backend::tables::sinh_cosh_grid + 4 * i;
        const Pair s{p[0], p[2]}, c{p[1], p[3]};
        const auto sh = math::shifted_hyperbolic<Ops>(r, s, c);
        return {x < 0 ? negate(sh) : sh, math::shifted_hyperbolic<Ops>(r, c, s)};
    }
}

} // namespace rotation

template <ComplexOp K> RotationResult rotation64(Complex<double> z) noexcept {
    using namespace rotation;
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    const double a = std::abs(y), b = std::abs(x);
    if constexpr (exponential_rotation<K>) {
        if (y == 0 && radix::detail::is_finite(x)) {
            if constexpr (K == ComplexOp::expm1)
                return {{elementary::expm1(x), y}, {}};
            else if constexpr (K == ComplexOp::exp2)
                return {{elementary::exp2(x), y}, {}};
            else
                return {{elementary::exp(x), y}, {}};
        }
    }
    if constexpr (tangent<K>) {
        if (!(radix::detail::is_finite(a) && radix::detail::is_finite(b)))
            return {nonfinite_tangent<K>(z), {}};
        if (y == 0.) return {tangent_value<K>(y, elementary::tanh(x)), {}};
        if (x == 0.) return {tangent_value<K>(elementary::tan(y), x), {}};
    } else if (!(a > 0 && radix::detail::is_finite(a) && b <= (K == ComplexOp::exp2 ? 2200. : 1500.) &&
                 (exponential_rotation<K> || b > 0)))
        return rotate_plain<K>(z);
    if (a < 0x1p-180 || a > 4096. || b > max_scale<K> || (!exponential_rotation<K> && b < 0x1p-180))
        return refine_products<K>(y, x);
    if constexpr (K == ComplexOp::expm1) {
        if (std::max(a, b) <= rotation::short_limit) {
            double out[2];
            bool retry = false;
            small_expm1<Ops>(x, y, b, out, [&](double l, double h) { retry |= l != h; });
            if (retry) return refine_products<K>(y, x);
            return {{out[0], out[1]}, {}};
        }
    }
    const auto r = argument<K, Ops>(y);
    const double code = r.hi * (math::two_over_pi * 256.) + math::rounding_bias;
    const auto i = std::bit_cast<std::uint64_t>(code);
    const auto [s, c] = backend::tables::rotations[i & 511];
    const auto phase =
        circular<Ops>(r, code - math::rounding_bias, i & 512 ? negate(s) : s, i & 512 ? negate(c) : c);
    if (a > 1. && std::min(std::abs(phase.sine.hi), std::abs(phase.cosine.hi)) < 0x1p-14)
        return refine_products<K>(y, x);
    double v[4]{};
    bool retry = false;
    products<K, Ops>(phase, factors<K>(x), v, [&](double l, double h) { retry |= l != h; });
    if (retry) return refine_products<K>(y, x);
    return {{v[0], v[1]}, {v[2], v[3]}};
}

#define RADIX_ROTATION64(op) template RotationResult rotation64<ComplexOp::op>(Complex<double>) noexcept
RADIX_ROTATION64(exp);
RADIX_ROTATION64(exp2);
RADIX_ROTATION64(expm1);
RADIX_ROTATION64(sin);
RADIX_ROTATION64(cos);
RADIX_ROTATION64(sinh);
RADIX_ROTATION64(cosh);
RADIX_ROTATION64(tan);
RADIX_ROTATION64(tanh);
RADIX_ROTATION64(sincos);
#undef RADIX_ROTATION64
} // namespace radix::elementary::detail
