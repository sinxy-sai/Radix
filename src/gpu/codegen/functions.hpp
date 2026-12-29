#pragma once

#include "kernel.hpp"
#include "complex/arithmetic.hpp"
#include "complex/fixed.hpp"
#include "complex/inverse.hpp"
#include "complex/inverse_refinement.hpp"
#include "complex/log.hpp"
#include "complex/power.hpp"
#include "complex/root.hpp"
#include "complex/rotation.hpp"
#include "complex/rotation_refinement.hpp"
#include "numeric/compensated.hpp"
#include "numeric/exponential.hpp"
#include "numeric/extra.hpp"
#include "numeric/integer.hpp"
#include "numeric/log.hpp"
#include "numeric/magnitude.hpp"
#include "numeric/phase.hpp"
#include "numeric/refinement.hpp"
#include "numeric/series.hpp"
#include "real/exponential.hpp"
#include "real/exp_grid.hpp"
#include "real/inverse.hpp"
#include "real/inverse_grid.hpp"
#include "real/log.hpp"
#include "real/log_grid.hpp"
#include "real/power.hpp"
#include "real/root.hpp"
#include "real/rotation.hpp"
#include "real/rotation_grid.hpp"
#include <bitset>

namespace radix::gpu::source {

inline constexpr auto complex_ops = R"(
FN pair_t cx_add(pair_t a,pair_t b){return pair_make(a.x+b.x,a.y+b.y);}
FN pair_t cx_sub(pair_t a,pair_t b){return pair_make(a.x-b.x,a.y-b.y);}
FN pair_t cx_neg(pair_t a){return pair_make(-a.x,-a.y);}
FN pair_t cx_conj(pair_t a){return pair_make(a.x,-a.y);}
FN pair_t cx_scale(pair_t z,real k){return pair_make(z.x*k,z.y*k);}
FN pair_t cx_i(pair_t z){return pair_make(-z.y,z.x);}
FN pair_t cx_mi(pair_t z){return pair_make(z.y,-z.x);}
FN real cx_nan(){return rdx_value(RDX_INF|(RDX_ONE>>1));}
)";

// Track each computation domain separately. A real power needs the
// shared positive-base kernel, but no complex phase or integer dot.
inline void emit_math_helpers(Kernel& out, bool wide, bool pairs, const tensor::TypedProgram& p) {
    using enum tensor::Operation;
    std::bitset<static_cast<unsigned>(count)> paired, reals;
    for (const auto& step : p.code()) {
        const auto op = step.instruction.op;
        if (op < count) (complex_type(step.compute) ? paired : reals).set(static_cast<unsigned>(op));
    }
    const auto has = [&](tensor::Operation op) { return paired[static_cast<unsigned>(op)]; };
    const auto needs = [&](tensor::Operation op) { return reals[static_cast<unsigned>(op)]; };
    const bool radius = needs(hypot) || has(magnitude);
    const bool argument = needs(atan2) || has(angle);
    const bool circle = needs(sin) || needs(cos) || needs(tan);
    const bool pi = needs(sinpi) || needs(cospi);
    const bool arcs = needs(asin) || needs(acos) || needs(atan);
    const bool inverse_hyper = needs(asinh) || needs(acosh) || needs(atanh);
    const bool logs = needs(pow) || needs(log) || needs(log2) || needs(log10) || needs(log1p);
    const bool hypers = needs(sinh) || needs(cosh) || needs(tanh);
    const bool exps = needs(pow) || needs(exp) || needs(exp2) || needs(expm1) || hypers;
    const bool real_math = circle || pi || logs || exps || arcs || inverse_hyper;
    if (needs(cbrt)) out << real_cbrt;
    if (!pairs && !radius && !argument && !real_math) return;
    out << (wide ? "#define RDX_LN2_LO 2.3190468138462996e-17\n"
                 : "#define RDX_LN2_LO (-1.904654299957768e-9f)\n");
    out << pair_type << complex_ops;
    const bool power = has(pow);
    const bool product = power || has(multiply);
    const bool quotient = power || has(divide);
    const bool root = power || has(sqrt);
    const bool increment = has(expm1);
    const bool exponential = power || has(exp) || increment;
    const bool trig = has(sin) || has(cos) || has(tan) || has(sinh) || has(cosh) || has(tanh);
    const bool rotation = exponential || has(exp2) || trig;
    const bool logarithm = power || has(log) || has(log1p) || has(log2) || has(log10);
    const bool inverse = has(asin) || has(acos) || has(atan) || has(asinh) || has(acosh) || has(atanh);

    if (product || quotient || root || radius) out << complex_products;
    if (radius) out << polar_magnitude;
    if (quotient || root) out << complex_comparison;
    if (product || quotient) out << complex_dot;
    if (product) out << complex_multiply;
    if (quotient) out << complex_divide;
    if (root) out << complex_root;

    const bool polar = logarithm || inverse || argument;
    if (real_math || polar || rotation) {
        emit_compensated(out, wide);
        out << extra_precision << rounding_guard;
    }
    if (circle || pi || hypers || rotation) out << precise_circle;
    if (exps || rotation) out << precise_exponential;
    if (hypers) out << precise_hyperbolic;
    if (logs || polar || arcs || inverse_hyper) out << precise_logarithm;
    if (arcs || inverse_hyper || polar) out << precise_inverse;

    if (rotation || circle || pi || exps)
        emit_factorial_series(out, wide, rotation || exps, rotation || circle || pi || hypers,
                              increment || needs(expm1), increment);
    if (rotation || exps) out << scaled_exponential;
    if (wide && (exps || power)) emit_exp_grid(out);
    if (exps) out << real_exponential;
    if (hypers) out << real_hyperbolic;
    if (needs(expm1)) out << real_increment;

    if (rotation || circle) emit_phase(out, wide, exponential || trig || circle, has(exp2) || power);
    if (wide && (circle || pi)) emit_rotation_grid(out);
    if (circle || rotation) out << precise_phase;
    if (circle) out << real_circular;
    if (pi) out << real_pi;
    if (rotation) {
        out << complex_circle << precise_direction;
        if (exponential || has(exp2)) out << precise_complex_exp << complex_exponential;
        if (trig) out << precise_complex_trig << complex_trigonometric;
        if (increment) out << precise_complex_increment << complex_increment;
    }

    if (polar || logs || arcs || inverse_hyper) {
        emit_log_series(out, wide);
        if (wide && (logs || inverse_hyper || power)) emit_log_grid(out);
        if (logs) out << real_logarithm;
        if ((arcs || polar) && wide) emit_inverse_grid(out);
        if (arcs) out << real_inverse;
        if (inverse_hyper) out << real_inverse_hyperbolic;
        if (polar) out << complex_argument;
        if (logarithm) out << complex_logarithm;
        if (inverse) out << precise_complex_inverse << complex_inverse;
    }

    if (power || needs(pow)) out << positive_power;
    if (needs(pow)) out << real_power;
    if (power) out << complex_power_helpers << complex_fixed << complex_power;
}

} // namespace radix::gpu::source
