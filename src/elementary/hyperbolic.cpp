#include <radix/elementary.hpp>
#include "elementwise.hpp"
#include "elementary/scalar/extended_dispatch.hpp"
#include "elementary/scalar/extended.hpp"
#include "elementary/scalar/sign.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace radix::elementary {
namespace {

using backend::Op;
namespace math = backend::math;
namespace refine = detail::refinement;
using Ops = math::Portable;
using Pair = math::Split<double>;

template <Op K, bool Refined> Pair direct(double x, int& scale) noexcept {
    constexpr auto operation = K == Op::exp ? Op::exp : Op::expm1;
    const double a = K == Op::tanh ? 2 * x : x;
    int k;
    Pair u;
    if constexpr (Refined) {
        u = refine::exp_significand<operation, Ops>(a, 1., k);
    } else {
        const double encoded = a * (32 * backend::exp_constants::inv_ln2) + math::rounding_bias;
        const double n = encoded - math::rounding_bias;
        k = static_cast<int>(n) >> 5;
        const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
        u = math::exp_kernel<operation, Ops>(a, n, backend::tables::exp_hi[i], backend::tables::exp_lo[i],
                                             K == Op::exp ? 0. : detail::binary_scale(-k));
    }
    if constexpr (K == Op::exp) {
        // Keep exp(x)/2 unscaled until the rounding check. For x >= 40
        // the omitted reciprocal contributes less than 2^-115 relative.
        scale = k - 1;
        return u;
    } else {
        const double s = detail::binary_scale(k);
        return math::from_expm1<K, Ops>(Pair{u.hi * s, u.lo * s});
    }
}

template <Op K, bool Refined> Pair evaluate(double x, int& scale) noexcept {
    if constexpr (math::inverse_hyperbolic<K>) {
        // Beyond this point log(2*x) is within 2^-900 of either answer.
        const bool large = K != Op::atanh && x >= 0x1p450;
        const Pair u =
            large ? Pair{x, 0.}
                  : math::hyperbolic_argument<K, Ops>(x, [](double y) { return detail::scalar_sqrt(y); });
        const Pair l = Refined ? refine::logarithm<Ops>(u.hi) : detail::log_positive<Ops>(u.hi);
        if (large) return refine::add(l, {constants::ln2<double>, 0x1.abc9e3b39803fp-56});
        return math::from_log<K>(l, u);
    } else {
        if constexpr (K != Op::tanh) {
            if (x >= 40.) return direct<Op::exp, Refined>(x, scale);
        }
        return direct<K, Refined>(x, scale);
    }
}

template <Op K, Real T> RADIX_COLD T retry(double x) noexcept {
    if constexpr (std::same_as<T, double>) {
        int scale = 0;
        const auto v = evaluate<K, true>(x, scale);
        // The log argument can be near one. Include an absolute term
        // for the errors in forming the argument and correcting log(u).
        const double radius = v.hi * math::hyperbolic_refined + math::hyperbolic_floor;
        const double lower = v.hi + (v.lo - radius), upper = v.hi + (v.lo + radius);
        if (lower == upper) return scale ? std::ldexp(lower, scale) : lower;
    }
    return detail::adaptive_hyperbolic<T>(K, x);
}

template <Op K, Real T> T magnitude(double x) noexcept {
    const T first = detail::first_hyperbolic<K, T, Ops>(x);
    if (first != T{}) return first;
    int scale = 0;
    const auto v = evaluate<K, false>(x, scale);
    if constexpr (std::same_as<T, float>) {
        const double d = scale ? v.hi * detail::binary_scale(scale) : v.hi;
        const auto lo = static_cast<float>(d * (1. - 0x1p-48));
        const auto hi = static_cast<float>(d * (1. + 0x1p-48));
        if (lo == hi) return lo;
    } else {
        if (math::within_limit(v, math::hyperbolic_limit)) return scale ? std::ldexp(v.hi, scale) : v.hi;
    }
    return retry<K, T>(x);
}

template <Op K, Real T> T checked_hyperbolic(T input) noexcept {
    constexpr T inf = std::numeric_limits<T>::infinity();
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    const double x = std::abs(static_cast<double>(input));
    if (x != x) return input;
    if constexpr (K == Op::acosh) {
        if (input < 1) return nan;
        if (input == 1) return T{0};
        if (input == inf) return input;
    } else {
        if (x <= 0x1p-28) return K == Op::cosh ? T{1} : input;
        if constexpr (K == Op::atanh) {
            if (x > 1) return nan;
            if (x == 1) return static_cast<T>(detail::copy_sign(inf, input));
        } else if constexpr (K == Op::tanh) {
            if (x >= 20.) return static_cast<T>(detail::copy_sign(1., input));
        } else if constexpr (K == Op::asinh) {
            if (x == inf) return input;
        } else {
            if (x >= (std::same_as<T, float> ? 90. : 711.))
                return K == Op::cosh ? inf : static_cast<T>(detail::copy_sign(inf, input));
        }
    }
    const T result = magnitude<K, T>(x);
    if constexpr (K == Op::cosh || K == Op::acosh)
        return result;
    else
        return static_cast<T>(detail::copy_sign(result, input));
}

} // namespace

namespace detail {

template <Op K, Real T> T portable_hyperbolic(T x) noexcept {
    return checked_hyperbolic<K>(x);
}

template float portable_hyperbolic<Op::sinh, float>(float) noexcept;
template float portable_hyperbolic<Op::cosh, float>(float) noexcept;
template float portable_hyperbolic<Op::tanh, float>(float) noexcept;
template float portable_hyperbolic<Op::asinh, float>(float) noexcept;
template float portable_hyperbolic<Op::acosh, float>(float) noexcept;
template float portable_hyperbolic<Op::atanh, float>(float) noexcept;
template double portable_hyperbolic<Op::sinh, double>(double) noexcept;
template double portable_hyperbolic<Op::cosh, double>(double) noexcept;
template double portable_hyperbolic<Op::tanh, double>(double) noexcept;
template double portable_hyperbolic<Op::asinh, double>(double) noexcept;
template double portable_hyperbolic<Op::acosh, double>(double) noexcept;
template double portable_hyperbolic<Op::atanh, double>(double) noexcept;

template <Op K, Real T> RADIX_KERNEL_INLINE T hyperbolic(T x) noexcept {
#ifdef RADIX_HAS_FMA
    return extended_entry<native_hyperbolic<K, T>, portable_hyperbolic<K, T>>(x);
#else
    return portable_hyperbolic<K>(x);
#endif
}

} // namespace detail

template <Real T> T sinh(T x) noexcept {
    return detail::hyperbolic<Op::sinh>(x);
}
RADIX_SIMD_UNARY(sinh);

template <Real T> T cosh(T x) noexcept {
    return detail::hyperbolic<Op::cosh>(x);
}
RADIX_SIMD_UNARY(cosh);

template <Real T> T tanh(T x) noexcept {
    return detail::hyperbolic<Op::tanh>(x);
}
RADIX_SIMD_UNARY(tanh);

template <Real T> T asinh(T x) noexcept {
    return detail::hyperbolic<Op::asinh>(x);
}
RADIX_SIMD_UNARY(asinh);

template <Real T> T acosh(T x) noexcept {
    return detail::hyperbolic<Op::acosh>(x);
}
RADIX_SIMD_UNARY(acosh);

template <Real T> T atanh(T x) noexcept {
    return detail::hyperbolic<Op::atanh>(x);
}
RADIX_SIMD_UNARY(atanh);

} // namespace radix::elementary
