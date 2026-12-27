#include <radix/elementary.hpp>
#include <radix/core/traits.hpp>

#include "core/backend/complex.hpp"
#include "elementary/kernels/complex_log.hpp"
#include "core/numeric/exact.hpp"
#include "elementary/scalar/trig.hpp"
#include "scaling.hpp"

#include <numbers>

namespace radix::elementary {
namespace detail {
using backend::Op;

// Near a rounding boundary the two-word approximation may not
// distinguish a tie, especially after scaling to the subnormal grid.
static bool ambiguous_scale(Pair p, int shift) noexcept {
    if (!within_limit(p, refined_limit)) return true;
    if (shift > -1021 || std::abs(p.lo) > std::abs(p.hi) * 0x1p-80) return false;
    const double units = std::ldexp(std::abs(p.hi), shift + 1074);
    return units - std::floor(units) == .5;
}

// Convert the angle before rounding it. atan2 alone has already lost the
// low word needed by log2 and log10. For log1p keep the tail of 1 + x too.
template <Op K> double log_angle(double x, double y) noexcept {
    if constexpr (K == Op::log) return elementary::atan2(y, x);
    constexpr auto base = K == Op::log1p ? Op::log : K;
    using Ops = math::Portable;
    if (std::isnan(x) || std::isnan(y)) return nan_value;
    Pair a{x, 0.};
    if constexpr (K == Op::log1p) {
        if (!radix::detail::is_finite(x)) return elementary::atan2(y, x);
        a = math::sum(1., x);
        if (a.lo == 0.) return elementary::atan2(y, a.hi);
    }
    const bool negative = std::signbit(a.hi);
    if (negative) a = {-a.hi, -a.lo};
    const Pair b{std::abs(y), 0.};
    const auto signed_angle = [&](double units) {
        const auto t = math::offset(units, Pair{});
        return std::copysign(math::log_result<base, Ops>(t).hi, y);
    };
    if (b.hi == 0.) return negative ? signed_angle(2.) : y;
    if (a.hi == 0.) return signed_angle(1.);
    if (a.hi == b.hi && a.lo == 0.) return signed_angle(negative ? 1.5 : .5);
    const bool swap = b.hi > a.hi;
    Pair n = swap ? a : b, d = swap ? b : a;
    if (d.hi == inf || n.hi < d.hi * 0x1p-90) {
        if (swap) return signed_angle(1.);
        if (negative) return signed_angle(2.);
        if (d.hi == inf) return std::copysign(0., y);
        int en, ed;
        const Pair u{std::frexp(n.hi, &en), 0.};
        const Pair v{std::frexp(d.hi, &ed), std::ldexp(d.lo, -ed)};
        const auto p = math::log_result<base, Ops>(math::quotient<Ops>(u, v));
        if constexpr (K == Op::log1p)
            if (ambiguous_scale(p, en - ed)) return exact_log1p_small_angle(x, y);
        return std::copysign(rescale(p, en - ed), y);
    }
    if (d.hi > 0x1p500 || d.hi < 0x1p-500) {
        const double f = d.hi > 1. ? 0x1p-600 : 0x1p600;
        n = {n.hi * f, n.lo * f};
        d = {d.hi * f, d.lo * f};
    }
    const auto r = math::quotient<Ops>(n, d);
    const auto t = inverse_cell<false, Ops>(r, 2 * unsigned(negative) + swap);
    const auto p = math::log_result<base, Ops>(t);
    if (within_limit(p, math::log_limit)) return std::copysign(p.hi, y);

    const bool shift = n.hi > .5 * d.hi;
    double units = shift ? .5 : 0.;
    if (swap) units = 1. - units;
    if (negative) units = 2. - units;
    const auto v = shift ? math::quotient<Ops>(refinement::add(n, {-d.hi, -d.lo}), refinement::add(n, d)) : r;
    const auto w = refine<Ops>(Series::arctangent, v);
    const auto angle = math::offset(units, swap != negative ? Pair{-w.hi, -w.lo} : w);
    return std::copysign(math::log_result<base, Ops>(angle).hi, y);
}

template <Op K> void phases(const double* x, const double* y, double* out, std::size_t n) noexcept {
    if constexpr (K == Op::log) {
        atan2_into<double>({y, n}, {x, n}, {out, n});
    } else {
#ifdef RADIX_HAS_FMA
        if (backend::use_fma() && n >= 4) return log_angles<K>(x, y, out, n);
#endif
        for (std::size_t i = 0; i < n; ++i) out[i] = log_angle<K>(x[i], y[i]);
    }
}

template <Op K> RADIX_COLD double unusual_radius(double x, double y, double norm) noexcept {
    using Ops = math::Portable;
    constexpr auto base = K == Op::log1p ? Op::log : K;
    if (std::isinf(x) || std::isinf(y)) return inf;
    if (std::isnan(x) || std::isnan(y)) return nan_value;

    // A rounded square can overflow, vanish below the subnormal grid or
    // erase the entire displacement from one. Form the polynomial once
    // on the exact product grid, then keep two words and a free exponent.
    const bool near = std::abs(norm - 1.) <= radius_limit;
    numeric::ExactSum<double> s;
    s.product(x, x);
    s.product(y, y);
    if constexpr (K == Op::log1p) {
        s.product(2., x);
        if (!near) s.product(1., 1.);
    } else if (near)
        s.product(-1., 1.);
    int e;
    Pair m{};
    m.hi = s.normalized(e, &m.lo);
    if (!m.hi) return near ? 0. : -inf;
    if (near) {
        if (e < -1074) return std::copysign(0., m.hi);
        // log1p(d) = d * (1 - d/2 + d^2/3 - ...). Leave 2^e
        // outside the product until after changing base and halving.
        if (e >= -110) {
            const auto f = binary_scale(e);
            const Pair d{m.hi * f, m.lo * f};
            m = math::multiply<Ops>(m, refinement::evaluate<Ops, 6>(d, backend::tables::log_extended));
        }
        const auto v = math::log_result<base, Ops>(m);
        if (ambiguous_scale(v, e - 1)) return exact_log_near_unit(K, x, y);
        return rescale(v, e - 1);
    }
    const auto offset = math::multiply<Ops>(Pair{double(e), 0.}, Pair{std::numbers::ln2, ln2_tail});
    const auto log = refinement::add(refinement::logarithm<Ops>(m.hi), {m.lo / m.hi, 0.});
    return .5 * math::log_result<base, Ops>(refinement::add(offset, log)).hi;
}

template <Op K> void radii(const double* x, const double* y, double* r, std::size_t n) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return log_radii<K>(x, y, r, n);
#endif
    using Ops = backend::math::Portable;
    for (std::size_t i = 0; i < n; ++i) r[i] = log_radius<K, Ops>(x[i], y[i]);
}

template <Op K, ComplexScalar T> T log_scalar(T z) noexcept {
    using R = typename T::value_type;
    double x = z.real(), y = z.imag(), r;
    radii<K>(&x, &y, &r, 1);
    return {R(r), R(log_angle<K>(x, y))};
}

template <Op K, ComplexScalar T> void log_vector(VectorView<T> x, std::span<T> out) {
    using R = typename T::value_type;
    backend::check_complex(x, out);
    constexpr std::size_t tile = 256;
    backend::complex_blocks(x.size(), 4096, [&](std::size_t first, std::size_t count) {
        for (std::size_t j = 0; j < count; j += tile) {
            const auto n = std::min(tile, count - j);
            const auto src = x.subspan(first + j, n);
            const auto dst = out.subspan(first + j, n);
            alignas(64) double a[tile], b[tile], r[tile], phase[tile];
            for (std::size_t i = 0; i < n; ++i) {
                a[i] = src[i].real();
                b[i] = src[i].imag();
            }
            radii<K>(a, b, r, n);
            phases<K>(a, b, phase, n);
            for (std::size_t i = 0; i < n; ++i) dst[i] = T(R(r[i]), R(phase[i]));
        }
    });
}

} // namespace detail

#define RADIX_COMPLEX_LOG(name)                                                                              \
    template <ComplexScalar T> T name(T x) noexcept {                                                        \
        return detail::log_scalar<backend::Op::name>(x);                                                     \
    }                                                                                                        \
    template <ComplexScalar T> void name##_into(VectorView<T> x, std::span<T> out) {                         \
        detail::log_vector<backend::Op::name>(x, out);                                                       \
    }                                                                                                        \
    template double detail::log_angle<backend::Op::name>(double, double) noexcept;                           \
    template double detail::unusual_radius<backend::Op::name>(double, double, double) noexcept;              \
    RADIX_COMPLEX_UNARY(name)

RADIX_COMPLEX_LOG(log);
RADIX_COMPLEX_LOG(log1p);
RADIX_COMPLEX_LOG(log2);
RADIX_COMPLEX_LOG(log10);
#undef RADIX_COMPLEX_LOG
} // namespace radix::elementary
