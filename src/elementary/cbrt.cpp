#include <radix/elementary.hpp>
#include "elementwise.hpp"
#include "elementary/scalar/extended_dispatch.hpp"
#include "elementary/scalar/roots.hpp"
#include "core/numeric/exact.hpp"

namespace radix::elementary {
namespace detail {

// An ambiguous interval contains a single midpoint l+h in [1,2].
// Evaluate m - (l+h)^3 as a sum of exact binary64 products. Its least
// nonzero bit is >= 2^-162. The midpoint cube is odd in these units for
// binary64 and cannot equal the input.
RADIX_COLD double cube_midpoint(double m, double lower, double upper) noexcept {
    const double l = lower, h = (upper - l) * 0.5;
    const double p = l * l, e = numeric::product_error(l, l, p);
    numeric::ExactSum<double> delta;
    delta.product(m, 1.);
    delta.product(-l, p);
    delta.product(-l, e);
    delta.product(-3 * h, p);
    delta.product(-3 * h, e);
    delta.product(-l, 3 * h * h);
    delta.product(-h, h * h);
    return delta.finite_sign() > 0 ? upper : lower;
}

template <Real T> T portable_cbrt(T x) noexcept {
    return cube_root<T, backend::math::Portable>(x);
}

// The FMA object also calls the portable path for non-normal inputs.
template float portable_cbrt(float) noexcept;
template double portable_cbrt(double) noexcept;

} // namespace detail

template <Real T> T cbrt(T x) noexcept {
#ifdef RADIX_HAS_FMA
    return detail::extended_entry<detail::native_cbrt<T>, detail::portable_cbrt<T>>(x);
#else
    return detail::portable_cbrt(x);
#endif
}

RADIX_SIMD_UNARY(cbrt);

} // namespace radix::elementary
