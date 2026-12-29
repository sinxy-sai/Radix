#include "rotation.hpp"

namespace radix::elementary::detail::rotation {

using Ops = math::Portable;

template <ComplexOp K> Parts<double> phase_parts(double y) noexcept {
    const double a = std::abs(y);
    ReducedAngle angle;
    if constexpr (K == ComplexOp::exp2)
        angle = a > 1 ? fixed_point_ln2(a) : ReducedAngle{0, argument<K, Ops>(a)};
    else
        angle = a > 1 ? fixed_point_reduce(a) : reduce_angle(a);
    return refined_phase<Ops>(angle, y < 0.);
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
        if (std::abs(value.hi) < 0x1p-28 * std::abs(x) || !math::within_limit(value, math::refined_limit))
            return exact_expm1_real(x, y);
        return value.hi;
    }
    if (!p.hi) return -1.;
    const int e = std::ilogb(p.hi) + shift;
    if (e < -55) return -1.;
    if (e > 120) return rescale(p, shift);
    const auto value = refinement::add({std::ldexp(p.hi, shift), std::ldexp(p.lo, shift)}, {-1., 0.});
    if (std::abs(value.hi) < 0x1p-28) return exact_expm1_real(x, y);
    if (!math::within_limit(value, math::refined_limit))
        return refine_rotation(ComplexOp::expm1, x, y, false, value.hi, false);
    return value.hi;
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
            const int exponent = shift + extra;
            v[i] = rescale(p, exponent);
            if (!ambiguous_scale(p, exponent)) return;
            const auto op = K == ComplexOp::sincos ? (i < 2 ? ComplexOp::sin : ComplexOp::cos) : K;
            // sin(y)*sinh(x) = x*y*(1+(x^2-y^2)/6+...). With both
            // arguments below 2^-60 the correction cannot change a
            // non-midpoint product of two 53-bit mantissas. At a tie,
            // use the sign of the correction. The quartic term is
            // negative when the two magnitudes coincide.
            if constexpr (K == ComplexOp::cos || K == ComplexOp::cosh || K == ComplexOp::sincos) {
                constexpr auto last = K == ComplexOp::sincos ? 3 : 1;
                if (i == last && std::max(std::abs(x), std::abs(y)) < 0x1p-60 && std::abs(v[i]) < 0x1p-1022) {
                    int ex, ey;
                    const auto r = math::raw_product<Ops>(Pair{std::frexp(std::abs(x), &ex), 0.},
                                                          Pair{std::frexp(std::abs(y), &ey), 0.});
                    const auto units = std::ldexp(r.hi, ex + ey + 1074);
                    const auto floor = std::uint64_t(units);
                    if (units - double(floor) == .5) {
                        const bool up = r.lo != 0. ? r.lo > 0. : std::abs(x) > std::abs(y);
                        v[i] = std::copysign(std::bit_cast<double>(floor + std::uint64_t(up)), v[i]);
                    } else {
                        v[i] = std::copysign(std::ldexp(r.hi, ex + ey), v[i]);
                    }
                    return;
                }
            }
            v[i] = refine_rotation(op, x, y, i & 1, v[i], false);
        },
        sine_shift, sinh_shift);
    return {{v[0], v[1]}, {v[2], v[3]}};
}

#define RADIX_REFINE_ROTATION(op)                                                                            \
    template RotationResult refine_products<ComplexOp::op>(double, double) noexcept
RADIX_REFINE_ROTATION(exp);
RADIX_REFINE_ROTATION(exp2);
RADIX_REFINE_ROTATION(expm1);
RADIX_REFINE_ROTATION(sin);
RADIX_REFINE_ROTATION(cos);
RADIX_REFINE_ROTATION(sinh);
RADIX_REFINE_ROTATION(cosh);
RADIX_REFINE_ROTATION(tan);
RADIX_REFINE_ROTATION(tanh);
RADIX_REFINE_ROTATION(sincos);
#undef RADIX_REFINE_ROTATION

} // namespace radix::elementary::detail::rotation
