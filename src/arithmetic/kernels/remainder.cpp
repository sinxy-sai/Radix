#include "remainder.hpp"
#include "core/backend/simd/real256.hpp"
#include <radix/arithmetic.hpp>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace radix::arithmetic::detail {

template <bool Nearest, Real T> T native_remainder(T x, T y) noexcept {
    const T a = std::abs(x), b = std::abs(y);
    // An integral quotient and a single fused subtraction give an exact
    // residual whenever it is in [0,b). This also covers a < b. Other
    // cases include exceptional inputs and quotients rounded up to a tie.
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr U inf = std::bit_cast<U>(std::numeric_limits<T>::infinity());
    constexpr U span = U{std::numeric_limits<T>::digits} << (std::numeric_limits<T>::digits - 1);
    const auto ax = std::bit_cast<U>(a), ay = std::bit_cast<U>(b);
    if (ay - 1 >= inf - 1 || ax >= inf || ax >= ay + span) return integer_remainder<Nearest>(x, y);
    const T q = [&] {
        if constexpr (!Nearest)
            return std::floor(a / b);
        else if constexpr (std::same_as<T, double>)
            return _mm_cvtsd_f64(
                _mm_round_sd(_mm_setzero_pd(), _mm_set_sd(a / b), _MM_FROUND_TO_NEAREST_INT));
        else
            return _mm_cvtss_f32(
                _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(a / b), _MM_FROUND_TO_NEAREST_INT));
    }();
    const T r = std::fma(-q, b, a);
    if constexpr (Nearest) {
        // A quotient close to a half-integer can round onto the tie
        // before rint. Accept only a strictly interior fused residual.
        if (std::abs(r) < b - std::abs(r)) return std::signbit(x) ? -r : r;
    } else if (std::bit_cast<U>(r) < ay)
        return backend::avx2::signed_magnitude(r, x);
    return integer_remainder<Nearest>(x, y);
}
template float native_remainder<false>(float, float) noexcept;
template float native_remainder<true>(float, float) noexcept;
template double native_remainder<false>(double, double) noexcept;
template double native_remainder<true>(double, double) noexcept;

} // namespace radix::arithmetic::detail

namespace radix::backend::avx2 {

template <Real T>
std::size_t remainder_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                             std::span<T> second) noexcept {
    return simd::Remainder<RealLanes<T>, T>::prefix(op, a, b, out, second);
}

template std::size_t remainder_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                                      std::span<float>) noexcept;
template std::size_t remainder_prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                                      std::span<double>) noexcept;

} // namespace radix::backend::avx2
