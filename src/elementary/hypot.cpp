#include <radix/elementary.hpp>
#include "elementwise.hpp"
#include "elementary/scalar/extended_dispatch.hpp"
#include "elementary/scalar/sqrt_kernel.hpp"
#include "core/backend/compensated.hpp"
#include "core/numeric/exact.hpp"

namespace radix::elementary {
namespace detail {

RADIX_COLD float finish_hypot(double xx, double yy, double root) noexcept {
    if (std::isnan(root)) {
        if (std::isinf(xx) || std::isinf(yy)) return std::numeric_limits<float>::infinity();
        return static_cast<float>(root);
    }
    // A midpoint has at most 25 significant bits. Its square is exact,
    // so compare against the leading sum first and break equality with
    // the exact TwoSum residual. Leave a true tie to the final conversion.
    const auto sum = numeric::sum(xx, yy);
    const double square = root * root;
    const auto difference = sum.hi == square ? sum.lo : sum.hi - square;
    const auto bits = std::bit_cast<std::uint64_t>(root);
    const auto adjacent = bits + (difference > 0) - (difference < 0);
    return static_cast<float>(std::bit_cast<double>(adjacent));
}

double portable_hypot(double x, double y) noexcept {
    using Ops = backend::math::Portable;
    const double a = x * x, b = y * y;
    auto sum = numeric::sum(a, b);
    sum.lo += Ops::residual(x, x, a) + Ops::residual(y, y, b);
    constexpr auto first = std::bit_cast<std::uint64_t>(0x1p-800);
    constexpr auto last = std::bit_cast<std::uint64_t>(0x1p880);
    if (std::bit_cast<std::uint64_t>(sum.hi) - first > last - first) return numeric::exact_hypot(x, y);
    const double r = scalar_sqrt(sum.hi);
    const double d = Ops::difference(sum.hi, r, r) + sum.lo;
    const auto bits = std::bit_cast<std::uint64_t>(r);
    const auto raw = std::bit_cast<std::uint64_t>(d);
    const auto down = raw >> 63;
    // The squared midpoint is r^2 +/- r*gap + gap^2/4. The leading
    // distance r*gap is an exact exponent change. The lower gap halves
    // at powers of two, so take the exponent after stepping downward.
    const auto exponent = (bits - down) & 0x7ff0000000000000ULL;
    const auto half = bits + exponent - (std::uint64_t{1075} << 52);
    const auto error = raw & 0x7fffffffffffffffULL;
    // Both thresholds are normal. The closest spacing on either side
    // is at least 2^-53 times the threshold. A guard of 1024 encodings
    // covers 2^-98 * sum.hi, including gap^2/4 and residual rounding.
    constexpr std::uint64_t guard = 1024;
    if (error - half + guard > 2 * guard && error < half + (std::uint64_t{1} << 52) - guard)
        return std::bit_cast<double>(error < half ? bits : bits + 1 - 2 * down);
    return numeric::exact_hypot(x, y);
}

double hypotenuse(double x, double y) noexcept {
#ifdef RADIX_HAS_FMA
    return extended_entry<numeric::fused_hypot, portable_hypot>(x, y);
#else
    return portable_hypot(x, y);
#endif
}

} // namespace detail

RADIX_SIMD_BINARY(hypot);

} // namespace radix::elementary
