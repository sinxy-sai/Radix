#include <radix/arithmetic.hpp>
#include <radix/core/constants.hpp>
#include <radix/core/traits.hpp>
#include "backend/scalar/elementwise.hpp"
#include "kernels/dispatch.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace radix::arithmetic {
namespace detail {

template<Real T>
std::size_t prefix(backend::Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   backend::Unary<T>, backend::Binary<T>) noexcept {
#ifdef RADIX_HAS_AVX2
    if (backend::avx2_enabled()) return backend::avx2::arithmetic_prefix(op, a, b, out);
#else
    (void)op; (void)a; (void)b; (void)out;
#endif
    return 0;
}

template<backend::Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, Fn op) {
    return backend::scalar::map<Kernel, prefix<T>>(x, op);
}

template<backend::Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Fn op) {
    return backend::scalar::map<Kernel, prefix<T>>(x, y, op);
}

}  // namespace detail

template<Real T> T add(T x, T y) noexcept { return x + y; }
template<Real T> T subtract(T x, T y) noexcept { return x - y; }
template<Real T> T multiply(T x, T y) noexcept { return x * y; }
template<Real T> T divide(T x, T y) noexcept { return x / y; }
template<Real T> T abs(T x) noexcept { return std::copysign(x, T{1}); }

namespace detail {

template<bool Round, Real T>
T integral_part(T x) noexcept {
    // The unbiased exponent determines how many low significand bits are fractional.
    using UInt = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr int fraction = NumericTraits<T>::digits - 1;
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    auto bits = std::bit_cast<UInt>(x);
    const int exponent = static_cast<int>((bits >> fraction) & (2 * bias + 1)) - bias;
    if (exponent < 0) {
        if constexpr (Round) {
            if (exponent == -1) return std::copysign(T{1}, x);
        }
        return std::copysign(T{0}, x);
    }
    if (exponent >= fraction) return x;  // Also preserves infinities and NaNs.
    const UInt mask = (UInt{1} << (fraction - exponent)) - 1;
    // Add exactly half an integer in the encoded magnitude before clearing
    // fractional bits. Carry into the exponent handles the next power of two.
    if constexpr (Round) bits += (mask >> 1) + 1;
    return std::bit_cast<T>(bits & ~mask);
}

}  // namespace detail

template<Real T>
T trunc(T x) noexcept {
    return detail::integral_part<false>(x);
}

template<Real T>
T floor(T x) noexcept {
    const T t = arithmetic::trunc(x);
    return t > x ? t - T{1} : t;
}

template<Real T>
T ceil(T x) noexcept {
    const T t = arithmetic::trunc(x);
    return t < x ? t + T{1} : t;
}

template<Real T>
T round(T x) noexcept {
    return detail::integral_part<true>(x);
}

template<Real T>
T fmod(T x, T y) noexcept {
    if (!std::isfinite(x) || std::isnan(y) || y == 0) return constants::quiet_nan<T>;
    const T ax = arithmetic::abs(x), ay = arithmetic::abs(y);
    if (ax < ay) return x;
    int ex, ey;
    T r = std::frexp(ax, &ex);
    const T d = std::frexp(ay, &ey);
    // Long division in radix two. The residual stays below 2d, making each
    // subtraction exact even when the original quotient would overflow.
    for (;;) {
        if (r >= d) r -= d;
        if (ex == ey || r == 0) break;
        r *= 2;
        --ex;
    }
    return std::copysign(std::ldexp(r, ey), x);
}

RADIX_SIMD_UNARY(abs);
RADIX_SIMD_UNARY(trunc);
RADIX_SIMD_UNARY(floor);
RADIX_SIMD_UNARY(ceil);
RADIX_SIMD_UNARY(round);
RADIX_SIMD_BINARY(add);
RADIX_SIMD_BINARY(subtract);
RADIX_SIMD_BINARY(multiply);
RADIX_SIMD_BINARY(divide);
RADIX_BINARY(fmod);

}  // namespace radix::arithmetic
