#include "structured.hpp"
#include "core/backend/simd/real256.hpp"

namespace radix::linalg::detail::structured {
namespace {

template <Real T> struct Block {
    using L = backend::avx2::RealLanes<T>;
    using V = typename L::V;
    static constexpr std::size_t width = sizeof(V) / sizeof(T);

    static bool finite(const T* row) noexcept {
        return !L::mask(
            L::template cmp<_CMP_NLT_UQ>(L::abs(L::load(row)), L::splat(std::numeric_limits<T>::infinity())));
    }
    static unsigned nonzero(const T* row) noexcept {
        return L::mask(L::template cmp<_CMP_NEQ_UQ>(L::load(row), L::splat(0)));
    }

    // An exact zero product sums to +0. A nonzero negative product can
    // round to -0. Fused addition of +0 preserves both rules in one step.
    static V times(V a, V b) noexcept {
        if constexpr (std::same_as<T, double>)
            return _mm256_fmadd_pd(a, b, L::splat(0));
        else
            return _mm256_fmadd_ps(a, b, L::splat(0));
    }
    static void scale(T* dst, T x, const T* row) noexcept { L::store(dst, times(L::splat(x), L::load(row))); }
    static V gather(const T* row, const std::int32_t* index) noexcept {
        if constexpr (std::same_as<T, double>)
            return _mm256_i32gather_pd(row, _mm_loadu_si128(reinterpret_cast<const __m128i*>(index)), 8);
        else
            return _mm256_i32gather_ps(row, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(index)), 4);
    }
    template <bool Shuffle>
    static void weighted(T* dst, const T* row, const T* weights, const std::int32_t* indices,
                         std::size_t j) noexcept {
        const V x = Shuffle ? gather(row, indices + j) : L::load(row + j);
        L::store(dst, times(x, L::load(weights + j)));
    }
};

} // namespace

template <Real T> bool product256(Operand<T> a, Operand<T> b, std::span<T> out) {
    return product<Block<T>>(a, b, out);
}
template bool product256(Operand<float>, Operand<float>, std::span<float>);
template bool product256(Operand<double>, Operand<double>, std::span<double>);

} // namespace radix::linalg::detail::structured
