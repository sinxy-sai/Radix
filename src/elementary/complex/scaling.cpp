#include "values.hpp"
#include "core/compiler.hpp"
#include "elementary/refinement/reduction.hpp"

#include <algorithm>

namespace radix::elementary::detail {

RADIX_COLD Complex<double> scaled_exp2(Complex<double> z, double sine, double cosine) noexcept {
    const double x = z.real(), y = z.imag();
    if (!radix::detail::is_finite(y) || std::isnan(x)) return std::exp(z * std::numbers::ln2);

    int boost = 0;
    if (std::abs(y) >= exp2_phase_limit) {
        // Reducing RN(y*ln(2)) would discard entire quadrants.
        const auto [quadrant, r] = fixed_point_ln2(std::abs(y));
        const auto [s, c] = elementary::sincos(r.hi);
        sine = std::fma(r.lo, c, s);
        cosine = std::fma(-r.lo, s, c);
        if (quadrant & 1) {
            std::swap(sine, cosine);
            cosine = -cosine;
        }
        if (quadrant & 2) {
            sine = -sine;
            cosine = -cosine;
        }
        if (y < 0) sine = -sine;
    } else if (std::abs(y) < 0x1p-960) {
        // Preserve a subnormal angle that will be magnified by 2^x.
        boost = 600;
        sine = elementary::ldexp(y, boost) * std::numbers::ln2;
        cosine = 1.;
    } else {
        const auto unit = correct_phase(y, y * std::numbers::ln2, sine, cosine);
        sine = unit.imag();
        cosine = unit.real();
    }
    // Apply the exponent last: one component can remain representable
    // even when exp2(x) alone would overflow.
    const int k = static_cast<int>(std::clamp(x, -2200., 2200.));
    const double m = std::abs(x) < 2200. ? elementary::exp2(x - k) : 1.;
    return {elementary::ldexp(m * cosine, k), elementary::ldexp(m * sine, k - boost)};
}

RADIX_COLD std::pair<Complex<double>, Complex<double>> scaled_rotation(ComplexOp op, double x, double s,
                                                                       double c) noexcept {
    const bool exp = op == ComplexOp::exp || op == ComplexOp::expm1;
    const double a = exp ? x : std::abs(x);
    // For |x|>700 the correction exp(-|x|)/2 to a hyperbolic
    // component is smaller than 2^-2000 relative to the leading term.
    // Beyond 1500 even the smallest nonzero direction overflows.
    const bool saturated = std::abs(a) > 1500.;
    const int n = saturated ? (a < 0 ? -2200 : 2200) : static_cast<int>(a * std::numbers::log2e);
    const double r = std::fma(-double(n), ln2_tail, std::fma(-double(n), std::numbers::ln2, a));
    const double m = saturated ? 1. : elementary::exp(r);
    const auto component = [&](double v) {
        const int boost = std::abs(v) < 0x1p-960 ? 600 : 0;
        const double u = boost ? elementary::ldexp(v, boost) : v;
        return elementary::ldexp(m * u, n - int(!exp) - boost);
    };
    const double real = component(c), imag = component(s);
    if (exp) return {{op == ComplexOp::expm1 ? real - 1 : real, imag}, {}};
    const double sign = std::copysign(1., x);
    if (op == ComplexOp::sinh) return {{sign * real, imag}, {}};
    if (op == ComplexOp::cosh) return {{real, sign * imag}, {}};
    const Complex<double> sine{imag, sign * real}, cosine{real, -sign * imag};
    if (op == ComplexOp::cos) return {cosine, {}};
    return {sine, cosine};
}

} // namespace radix::elementary::detail
