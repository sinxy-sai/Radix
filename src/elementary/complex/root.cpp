#include "root.hpp"
#include "scaling.hpp"
#include "arithmetic/dyadic.hpp"
#include "core/backend/complex.hpp"
#include "core/backend/simd/features.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <type_traits>

namespace radix::elementary {
namespace detail::complex_root {

// At a rounding boundary m, compare the two roots with m by evaluating
// 4 m^2 (m^2 - x) - y^2 for the larger root, or the same polynomial
// with +x for the smaller one. Each has exactly one positive zero.
// Even the midpoint halfway to the least subnormal is a dyadic.
template <Real R> R correct(double x, double y, R estimate, bool large) noexcept {
    using namespace arithmetic::detail;
    using U = std::conditional_t<std::same_as<R, float>, std::uint32_t, std::uint64_t>;
    constexpr int width = std::numeric_limits<R>::digits - 1;
    constexpr int bias = std::numeric_limits<R>::max_exponent - 1;
    constexpr U lead = U(1) << width;
    const Dyadic a(x), b(y);
    const auto word = std::bit_cast<U>(estimate);
    const auto compare = [&](U lower) {
        const int exponent = int(lower >> width);
        const auto digits = (lower & (lead - 1)) | (exponent ? lead : 0);
        const int e = 2 * (std::max(1, exponent) - bias - width - 1);
        const arithmetic::BigInt m(2 * digits + 1);
        const auto square = m * m;
        const int k = std::min({2 + 2 * e, 2 + e + a.exponent, 2 * b.exponent});
        const auto fourth = power_of_two(2 + 2 * e - k) * square * square;
        const auto mixed = power_of_two(2 + e + a.exponent - k) * a.mantissa * square;
        const auto rhs = power_of_two(2 * b.exponent - k) * b.mantissa * b.mantissa;
        const auto lhs = large ? fourth - mixed : fourth + mixed;
        return lhs == rhs ? 0 : lhs > rhs ? 1 : -1;
    };
    if (word) {
        const int side = compare(word - 1);
        if (side > 0 || (side == 0 && (word & 1))) return std::bit_cast<R>(U(word - 1));
    }
    const int side = compare(word);
    if (side < 0 || (side == 0 && (word & 1))) return std::bit_cast<R>(U(word + 1));
    return estimate;
}

template float correct(double, double, float, bool) noexcept;
template double correct(double, double, double, bool) noexcept;

std::pair<double, double> scaled(double x, double y) noexcept {
    using namespace backend::math;
    // Scale by an even exponent for an exact square-root correction.
    int exponent;
    std::frexp(std::max(x, y), &exponent);
    const int k = exponent >> 1;
    const double a = std::ldexp(x, -2 * k), b = std::ldexp(y, -2 * k);
    int shift = k;
    double numerator = b;
    // When y/x < 2^-63 its contribution to the radius is below
    // the two-word error budget. Never drop it from the quotient.
    const bool tiny = b < 0x1p-64;
    if (tiny) {
        int e;
        numerator = std::frexp(y, &e);
        shift = e - k;
    }
    auto [t, u] = parts<double, Scalar<Portable>>(a, tiny ? 0. : b, numerator);
    t = fast_sum(t.hi, t.lo);
    u = fast_sum(u.hi, u.lo);
    const double major = std::ldexp(t.hi, k);
    const double minor = rescale(u, shift);
    bool uncertain = !within_limit(u, refined_limit);
    if (shift < -1019 && std::abs(u.lo) <= 0x1p-77 * u.hi) {
        const double units = std::ldexp(u.hi, shift + 1074);
        if (units - std::floor(units) == .5) {
            // For x a power of four the leading quotient is exact,
            // and adding y^2 to the radius strictly decreases it.
            if (tiny && a == 1.) return {major, std::bit_cast<double>(std::uint64_t(units))};
            uncertain = true;
        }
    }
    return {within_limit(t, refined_limit) ? major : correct(x, y, major, true),
            uncertain ? correct(x, y, minor, false) : minor};
}

} // namespace detail::complex_root

template <ComplexScalar T> T sqrt(T z) noexcept {
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return detail::complex_root::fused(z);
#endif
    return detail::complex_root::scalar<backend::math::Portable>(z);
}

template <ComplexScalar T> void sqrt_into(VectorView<T> x, std::span<T> out) {
    backend::check_complex(x, out);
    backend::complex_blocks(x.size(), 4096, [&](std::size_t first, std::size_t count) {
#ifdef RADIX_HAS_FMA
        if (backend::use_fma())
            return detail::complex_root::batch(x.data() + first, out.data() + first, count);
#endif
        for (std::size_t i = first; i < first + count; ++i)
            out[i] = detail::complex_root::scalar<backend::math::Portable>(x[i]);
    });
}

RADIX_COMPLEX_UNARY(sqrt);
} // namespace radix::elementary
