#include "power.hpp"
#include <limits>
#include <radix/arithmetic/complex.hpp>
#include "arithmetic/dyadic.hpp"
#include "core/backend/complex.hpp"
#include "core/backend/simd/features.hpp"
#include "core/numeric/exact.hpp"
#include "elementary/refinement/narrow.hpp"

namespace radix::elementary {
namespace detail::complex_power {
namespace {
using Ops = math::Portable;
using rotation::negate;

// A polar coordinate can lie below the binary64 grid even though
// multiplying by the final exponential brings the component back.
struct Scaled {
    Pair value{};
    int shift{};

    Pair get() const noexcept { return {std::ldexp(value.hi, shift), std::ldexp(value.lo, shift)}; }
    int exponent(double v) const noexcept {
        return v && value.hi ? std::ilogb(v) + std::ilogb(value.hi) + shift : -8192;
    }
    Pair times(double v, int e) const noexcept {
        if (!v || !value.hi) return {};
        int k;
        const auto m = std::frexp(v, &k);
        const auto p = math::log_times<Ops>(value, m);
        return {std::ldexp(p.hi, k + shift - e), std::ldexp(p.lo, k + shift - e)};
    }
};

// Compute log|z| with an unrounded displacement near the unit circle.
Scaled log_magnitude(double x, double y) noexcept {
    numeric::ExactSum<double> s;
    s.product(x, x);
    s.product(y, y);
    const bool near = std::max(std::abs(x), std::abs(y)) < 2. && std::abs(x * x + y * y - 1.) < 0x1p-9;
    if (near) s.product(-1., 1.);
    int e;
    Pair m{};
    m.hi = s.normalized(e, &m.lo);
    if (near) {
        if (e < -360) return {m, e - 1};
        const Pair q{std::ldexp(m.hi, e - 1), std::ldexp(m.lo, e - 1)};
        const Pair d{q.hi * 2., q.lo * 2.};
        return {math::multiply<Ops>(q, refinement::evaluate<Ops>(d, backend::tables::log_extended)), 0};
    }
    const auto base = math::multiply<Ops>(Pair{double(e), 0.}, Pair{std::numbers::ln2, ln2_tail});
    const auto l = refinement::add(refinement::logarithm<Ops>(m.hi), {m.lo / m.hi, 0.});
    const auto p = refinement::add(base, l);
    return {{p.hi * .5, p.lo * .5}, 0};
}

// With an infinite factor only the sign of Re(w log z) survives.
// Opposite infinite contributions leave both components undefined.
template <ComplexScalar T> T limiting_power(T z, T w) noexcept {
    using R = typename T::value_type;
    constexpr R infinity = std::numeric_limits<R>::infinity();
    constexpr R nan = std::numeric_limits<R>::quiet_NaN();
    const double x = z.real(), y = z.imag(), a = w.real(), b = w.imag();
    const bool unbounded = std::isinf(x) || std::isinf(y);
    const bool unknown = std::isnan(x) || std::isnan(y);
    if (z == T{}) {
        if (std::isinf(b) && !std::isinf(a)) return {nan, nan};
        if (a > 0.) return T{};
        return {a < 0. ? infinity : nan, nan};
    }
    if ((unknown && !unbounded) || (unbounded && (a == 0. || std::isnan(a)))) return {nan, nan};
    int growth = 0;
    if (unbounded || std::isinf(a)) {
        int side = 1;
        if (!unbounded && std::max(std::abs(x), std::abs(y)) <= 1.) {
            if (std::abs(x) == 1. || std::abs(y) == 1.)
                side = x != 0. && y != 0.;
            else
                side = log_magnitude(x, y).value.hi > 0. ? 1 : -1;
        }
        growth = a < 0. ? -side : side;
    }
    if (std::isinf(b) && !unknown && (x < 0. || y != 0.) && !(x == infinity && std::isfinite(y)))
        growth += std::signbit(y) == std::signbit(b) ? -1 : 1;
    if (growth < 0) return T{};
    return {growth > 0 ? infinity : nan, nan};
}

// Keep the quadrant symbolic. A nearly axial base raised to an
// integral power can have a component much smaller than the error
// in even a two-word approximation of pi/2.
struct Angle {
    double units;
    Scaled delta;
};

Angle argument(double x, double y) noexcept {
    const double ax = std::abs(x), ay = std::abs(y);
    const bool swap = ay > ax, negative = x < 0.;
    double n = swap ? ax : ay, d = swap ? ay : ax;
    double units = n == d ? .5 : swap ? 1. : 0.;
    if (negative) units = 2. - units;
    Scaled delta{};
    if (n && n != d) {
        int en, ed;
        const auto mn = std::frexp(n, &en), md = std::frexp(d, &ed);
        const int e = en - ed;
        if (e < -360) {
            const auto r = math::quotient<Ops>(Pair{mn, 0.}, Pair{md, 0.});
            delta = {r, e};
        } else {
            delta.value = refined_angle<Ops>({std::ldexp(mn, e), 0.}, {md, 0.}, false, false);
        }
    }
    if ((swap != negative) != std::signbit(y)) delta.value = negate(delta.value);
    return {std::copysign(units, y), delta};
}

// A positive integral power can land exactly on a rounding boundary.
// Resolve it as (p + iq)^n times a common power of two.
template <ComplexScalar T> T integer_power(T z, unsigned n) noexcept {
    using R = typename T::value_type;
    using arithmetic::BigInt;
    using arithmetic::detail::Dyadic;
    using arithmetic::detail::power_of_two;
    const Dyadic a(std::abs(z.real())), b(std::abs(z.imag()));
    const int e = std::min(a.exponent, b.exponent);
    const auto integer = [&](Dyadic x, bool minus) {
        const auto v = power_of_two(x.exponent - e) * x.mantissa;
        return minus ? -v : v;
    };
    struct Parts {
        BigInt x, y;
    };
    const auto multiply = [](const Parts& u, const Parts& v) -> Parts {
        return {u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x};
    };
    Parts x{integer(a, z.real() < 0), integer(b, z.imag() < 0)}, result{1, 0};
    const int shift = static_cast<int>(n) * e;
    for (;;) {
        if (n & 1) result = multiply(result, x);
        if (!(n >>= 1)) break;
        x = multiply(x, x);
    }
    const auto rounded = [&](const BigInt& v) {
        const auto t = v.negative() ? -v : v;
        const auto r = shift > 0 ? arithmetic::detail::nearest<R>(t * power_of_two(shift), 0)
                                 : arithmetic::detail::nearest<R>(t, -shift);
        return v.negative() ? -r : r;
    };
    return {rounded(result.x), rounded(result.y)};
}

template <ComplexScalar T> T polar(Scaled l, Angle t, T base, T power) noexcept {
    double a = power.real(), b = power.imag();
    using R = typename T::value_type;
    const auto theta = math::offset(t.units, t.delta.get());
    const auto scale = refinement::add(math::log_times<Ops>(l.get(), a), math::log_times<Ops>(theta, -b));
    const auto u = math::log_times<Ops>(Pair{t.units, 0.}, std::abs(a) > 0x1p50 ? std::fmod(a, 8.) : a);
    const auto n = std::round(u.hi);
    auto fraction = math::sum(u.hi - n, u.lo);
    const int exponent =
        std::max({fraction.hi ? std::ilogb(fraction.hi) : -8192, t.delta.exponent(a), l.exponent(b)});
    const bool tiny = exponent < -360;
    const int extra = tiny && exponent > -8192 ? exponent : 0;
    fraction = {std::ldexp(fraction.hi, -extra), std::ldexp(fraction.lo, -extra)};
    const auto turn = math::multiply<Ops>(fraction, {math::half_pi, math::half_pi_low});
    const auto first = t.delta.times(a, extra);
    const auto second = l.times(b, extra);
    const auto phase = refinement::add(turn, refinement::add(first, second));
    const auto largest = std::max({std::abs(first.hi), std::abs(second.hi), std::abs(turn.hi)});
    if (std::abs(phase.hi) < 0x1p-24 * largest) {
        if (const auto v = wide_complex_power(base.real(), base.imag(), a, b, std::same_as<R, float>))
            return static_cast<T>(*v);
    }
    const bool negative = std::signbit(phase.hi);
    ReducedAngle angle{};
    const int quadrant = static_cast<int>(std::fmod(n, 4.));
    rotation::Parts<double> p;
    if (tiny) {
        p = {phase, {1., 0.}};
        if (quadrant & 1) {
            std::swap(p.sine, p.cosine);
            p.cosine = negate(p.cosine);
        }
        if (quadrant & 2) {
            p.sine = negate(p.sine);
            p.cosine = negate(p.cosine);
        }
    } else {
        angle = reduce_angle(std::abs(phase.hi));
        angle.quadrant += static_cast<unsigned>(negative ? -quadrant : quadrant);
        angle.remainder = refinement::add(angle.remainder, {negative ? -phase.lo : phase.lo, 0.});
        p = rotation::refined_phase<Ops>(angle, negative);
    }
    int shift = scale.hi < 0. ? -8192 : 8192;
    const auto f =
        std::abs(scale.hi) > 4096. ? Pair{1., 0.} : refinement::exp_significand<Op::exp, Ops>(scale, shift);
    bool uncertain = false;
    const auto finish = [&](Pair component, bool small) {
        const auto v = math::multiply<Ops>(component, f);
        const int e = shift + (tiny && small ? extra : 0);
        auto rounded = rescale(v, e);
        if constexpr (std::same_as<R, float>) {
            if (single_midpoint(rounded)) {
                if (std::abs(v.lo) > std::abs(v.hi) * 0x1p-84)
                    rounded = std::nextafter(rounded, std::copysign(inf, v.lo));
                else
                    uncertain = true;
            }
        } else if (v.hi && ambiguous_scale(v, e))
            uncertain = true;
        return R(rounded);
    };
    T result{finish(p.cosine, quadrant & 1), finish(p.sine, !(quadrant & 1))};
    if (!largest) {
        // The phase is an exact number of quadrants. Retain the sign
        // of the approach on the unit axes and the diagonal rays.
        if (quadrant & 1)
            result.real(R{});
        else {
            bool below = std::signbit(base.imag()) != std::signbit(a);
            if (std::abs(base.real()) == std::abs(base.imag()))
                below = (below != (base.real() < 0)) != ((quadrant & 3) == 0);
            result.imag(below ? -R{} : R{});
        }
        return result;
    }
    if (uncertain && !b && a > 0. && a <= 128. && a == std::trunc(a))
        return integer_power(base, static_cast<unsigned>(a));
    if (uncertain && b && largest > 0.) {
        if (const auto v = wide_complex_power(base.real(), base.imag(), a, b, std::same_as<R, float>))
            return static_cast<T>(*v);
    }
    return result;
}
} // namespace

template <ComplexScalar T> RADIX_COLD T refined(T z, T w) noexcept {
    using R = typename T::value_type;
    if (w == T{}) return T{1};
    const double x = z.real(), y = z.imag(), a = w.real(), b = w.imag();
    if (z == T{} || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(a) || !std::isfinite(b))
        return limiting_power(z, w);
    if (b == 0.) {
        if (!y && (x > 0. || a == std::trunc(a))) {
            const bool direction = std::signbit(a) != std::signbit(y);
            const bool log_sign = std::signbit(b) != (std::abs(x) < 1.);
            const bool odd = std::fmod(std::abs(a), 2.) == 1.;
            const bool below = std::abs(x) == 1. ? (x < 0. || direction)
                               : x < 0.          ? (log_sign != odd)
                                                 : direction && log_sign;
            return {elementary::pow(R(x), R(a)), below ? -R{} : R{}};
        }
        if (!x && a == std::trunc(a)) {
            const int q = static_cast<int>(std::fmod(y < 0. ? -a : a, 4.)) & 3;
            const auto value = elementary::pow(R(std::abs(y)), R(a));
            // Sign of the transverse derivative a*(iy)^(a-1).
            const int previous = (q + (y < 0. ? 1 : 3)) & 3;
            const bool below = (std::signbit(x) != (a < 0.)) != (previous >= 2);
            const R zero = below ? -R{} : R{};
            if (q & 1) return {zero, q == 1 ? value : -value};
            return {q ? -value : value, zero};
        }
        if (a == 1.) return z;
        if (a == .5) return elementary::sqrt(z);
        if (a == 2.) return arithmetic::multiply(z, z);
        if (a == -1.) return arithmetic::divide(T{1}, z);
    }
    if (std::max(std::abs(a), std::abs(b)) > 0x1p36) {
        // At a unit axis log|z| vanishes and the phase is periodic
        // in Re(w). Reduce before multiplying by pi, even for DBL_MAX.
        if ((x == 0. && std::abs(y) == 1.) || (y == 0. && std::abs(x) == 1.)) {
            if (x == 1.) return T{1};
            return polar<T>({}, argument(x, y), z, T{R(std::fmod(a, 4.)), R(std::clamp(b, -4096., 4096.))});
        }
        // Diagonal phases are exact multiples of pi/4. Beyond 2^120
        // the exponent is a multiple of eight and the radius saturates.
        if (!b && std::abs(x) == std::abs(y)) {
            const double e = std::clamp(a, -0x1p120, 0x1p120);
            return polar<T>(log_magnitude(x, y), argument(x, y), z, T{R(e)});
        }
        if (const auto result = wide_complex_power(x, y, a, b, std::same_as<R, float>))
            return static_cast<T>(*result);
        return static_cast<T>(std::pow(Complex<double>(z), Complex<double>(w)));
    }
    return polar<T>(log_magnitude(x, y), argument(x, y), z, w);
}

template Complex<float> refined(Complex<float>, Complex<float>) noexcept;
template Complex<double> refined(Complex<double>, Complex<double>) noexcept;
} // namespace detail::complex_power

template <ComplexScalar T> T pow(T z, T w) noexcept {
    namespace impl = detail::complex_power;
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return impl::fused(z, w);
#endif
    return impl::scalar<backend::math::Portable>(z, w);
}

template <ComplexScalar T> void pow_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    namespace impl = detail::complex_power;
    backend::check_complex(x, y, out);
    backend::complex_blocks(out.size(), 2048, [&](std::size_t first, std::size_t n) {
#ifdef RADIX_HAS_FMA
        if (backend::use_fma()) return impl::batch(x, y, out.data(), first, n);
#endif
        for (auto i = first; i < first + n; ++i)
            out[i] =
                impl::scalar<backend::math::Portable>(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]);
    });
}
RADIX_COMPLEX_BINARY(pow);

} // namespace radix::elementary
