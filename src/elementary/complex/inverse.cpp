#include "inverse.hpp"
#include "scaling.hpp"
#include "elementary/kernels/complex_log.hpp"
#include <numbers>
#include <limits>
#include <radix/elementary.hpp>
#include "core/backend/complex.hpp"

namespace radix::elementary {
namespace detail::inverse_complex {
namespace {
using Ops = Scalar<math::Portable>;
constexpr double half_pi = std::numbers::pi / 2.;

// Preserve the determinate component at infinity even when
// the other input is NaN. Use the same quadrant mapping as for
// finite inputs, including the sign on each side of a branch cut.
template <Op K, ComplexScalar T> T nonfinite(T z) noexcept {
    using R = typename T::value_type;
    const double re = z.real(), im = z.imag();
    const double x = swap_axes<K> ? im : re, y = swap_axes<K> ? re : im;
    const bool unbounded = std::isinf(x) || std::isinf(y);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    double angle, log;
    if constexpr (arctangent<K>) {
        angle = unbounded && !std::isnan(x) ? half_pi : nan;
        log = unbounded || y == 0. ? 0. : nan;
    } else {
        if constexpr (complementary<K>)
            angle = K == Op::acos && x == 0. ? half_pi : elementary::atan2(std::abs(y), x);
        else
            angle = x == 0. ? 0. : elementary::atan2(std::abs(x), std::abs(y));
        log = unbounded ? std::numeric_limits<double>::infinity() : nan;
    }
    const auto [r, i] = apply_signs<K, Ops>(re, im, angle, log);
    return {R(r), R(i)};
}

// The small component can be subnormal even though the denominator is
// normal. Divide normalized mantissas first and round once at the end.
double scaled_ratio(double y, Pair d, int shift = 0) noexcept {
    if (!y) return 0.;
    int e;
    const auto n = std::frexp(y, &e);
    return rescale(math::quotient<Ops>(Pair{n, 0.}, d), e + shift);
}

// The quotient can approach a midpoint to more than 106 bits when
// x is adjacent to one. Resolve these cases with the original inputs.
double atan_ratio(double x, double y, Pair d, int shift = 0) noexcept {
    if (!y) return 0.;
    int en, ed;
    const auto n = std::frexp(y, &en);
    const auto h = std::frexp(d.hi, &ed);
    const auto p = math::quotient<Ops>(Pair{n, 0.}, Pair{h, std::ldexp(d.lo, -ed)});
    shift += en - ed;
    if (shift < -1076) return 0.;
    if (ambiguous_scale(p, shift)) return exact_atan_imag(x, y);
    return rescale(p, shift);
}

Pair square(double x) noexcept {
    const auto p = x * x;
    return {p, Ops::residual(x, x, p)};
}

// At |z| > 2^160 the first relative correction is O(|z|^-2).
// Normalize both components together for the radius, but retain the
// original numerator for the small component of atan.
template <Op K> std::pair<double, double> large(double x, double y, double sx) noexcept {
    const int e = std::ilogb(std::max(x, y));
    const auto r = square_radius<false, Ops>(std::ldexp(x, -e), std::ldexp(y, -e));
    if constexpr (arctangent<K>) {
        return {half_pi, atan_ratio(x, y, r, -2 * e)};
    } else {
        const auto offset =
            math::multiply<Ops>(Pair{double(2 * e + 2), 0.}, Pair{std::numbers::ln2, ln2_tail});
        const auto l = radius_result<Op::log, Ops>(r, refinement::logarithm<Ops>(r.hi));
        const auto angle = complementary<K> ? elementary::atan2(y, sx) : elementary::atan2(x, y);
        return {angle, .5 * refinement::add(offset, l).hi};
    }
}

// Within 2^-160 of an axis, the first omitted term is quadratic
// in the small coordinate. Treat the branch points separately.
template <Op K> std::pair<double, double> near_axis(double x, double y, double sx) noexcept {
    constexpr Pair one{1., 0.};
    if constexpr (arctangent<K>) {
        if (y < minimum) {
            const auto d = add(one, square(x));
            if (x == 1. && y < 0x1p-1021) {
                // Im atan(1+iy) = y/2 - y^3/12 + ... . Break ties down.
                return {std::numbers::pi / 4., std::bit_cast<double>(std::bit_cast<std::uint64_t>(y) >> 1)};
            }
            return {elementary::atan(x), atan_ratio(x, y, d)};
        }
        if (y < 1.) return {scaled_ratio(x, add(one, negate(square(y)))), elementary::atanh(y)};
        if (y == 1.) {
            if (!x) return {0., inf};
            const auto value =
                refinement::add({std::numbers::ln2, ln2_tail}, negate(refinement::logarithm<Ops>(x)));
            return {half_pi * .5, .5 * value.hi};
        }
        const auto dy = math::sum(y, -1.);
        const auto t = math::quotient<Ops>(Pair{4. * y, 0.}, math::raw_product<Ops>(dy, dy));
        return {half_pi, .25 * log_increment<K, Ops>(t, x, y)};
    } else {
        if (x < minimum) {
            const auto d = root<Ops>(add(one, square(y)));
            return {complementary<K> ? half_pi : scaled_ratio(x, d), elementary::asinh(y)};
        }
        if (x < 1.) {
            const auto angle = complementary<K> ? elementary::acos(sx) : elementary::asin(x);
            return {angle, scaled_ratio(y, root<Ops>(add(one, negate(square(x)))))};
        }
        const double log = x == 1. ? std::sqrt(y) : elementary::acosh(x);
        if constexpr (!complementary<K>) return {half_pi, log};
        if (sx < 0.) return {std::numbers::pi, log};
        const auto angle = x == 1. ? log : scaled_ratio(y, root<Ops>(add(square(x), negate(one))));
        return {angle, log};
    }
}
} // namespace

template <Op K, ComplexScalar T> RADIX_COLD T exceptional(T z) noexcept {
    using R = typename T::value_type;
    const double re = z.real(), im = z.imag();
    const double sx = swap_axes<K> ? im : re;
    const double x = std::abs(sx), y = std::abs(swap_axes<K> ? re : im);
    if (!std::isfinite(x) || !std::isfinite(y)) return nonfinite<K>(z);
    const auto [a, b] = std::max(x, y) > maximum ? large<K>(x, y, sx) : near_axis<K>(x, y, sx);
    const auto [r, i] = apply_signs<K, Ops>(re, im, a, b);
    return {R(r), R(i)};
}
} // namespace detail::inverse_complex

namespace {
using backend::Op;
namespace impl = detail::inverse_complex;

template <Op K, ComplexScalar T> T inverse_value(T z) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return impl::fused<K>(z);
#endif
    return impl::scalar<K, backend::math::Portable>(z);
}

template <Op K, ComplexScalar T> void inverse_into(VectorView<T> x, std::span<T> out) {
    backend::check_complex(x, out);
    backend::complex_blocks(x.size(), 2048, [&](std::size_t first, std::size_t count) {
#ifdef RADIX_HAS_FMA
        if (backend::use_fma()) return impl::batch<K>(x.data() + first, out.data() + first, count);
#endif
        for (std::size_t i = first; i != first + count; ++i)
            out[i] = impl::scalar<K, backend::math::Portable>(x[i]);
    });
}
} // namespace

#define RADIX_COMPLEX_INVERSE(name)                                                                          \
    template <ComplexScalar T> T name(T x) noexcept {                                                        \
        return inverse_value<Op::name>(x);                                                                   \
    }                                                                                                        \
    template <ComplexScalar T> void name##_into(VectorView<T> x, std::span<T> out) {                         \
        inverse_into<Op::name>(x, out);                                                                      \
    }                                                                                                        \
    RADIX_COMPLEX_UNARY(name)

RADIX_COMPLEX_INVERSE(asin);
RADIX_COMPLEX_INVERSE(acos);
RADIX_COMPLEX_INVERSE(atan);
RADIX_COMPLEX_INVERSE(asinh);
RADIX_COMPLEX_INVERSE(acosh);
RADIX_COMPLEX_INVERSE(atanh);
#undef RADIX_COMPLEX_INVERSE
} // namespace radix::elementary
