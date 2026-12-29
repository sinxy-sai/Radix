#include "complex_precision.hpp"
#include "core/backend/simd/complex4.hpp"
#include "core/backend/simd/double4_fma.hpp"

namespace radix::arithmetic::detail {
namespace {
using backend::avx2::D4;
using backend::avx2::magnitude;
struct Four : backend::avx2::FusedProducts {
    using Packet = backend::avx2::Complex4;
    static D4 negate(D4 x) noexcept { return _mm256_xor_pd(x.v, _mm256_set1_pd(-0.)); }
    static __m256d zeros(D4 x) noexcept { return _mm256_cmp_pd(x.v, _mm256_setzero_pd(), _CMP_EQ_OQ); }
    static unsigned mask(__m256d m) noexcept { return _mm256_movemask_pd(m); }
    static __m256d exact_correction(D4 p, D4 q, D4 tail) noexcept {
        const auto minimum = _mm256_min_pd(abs(p).v, abs(q).v);
        return _mm256_and_pd(zeros(tail), _mm256_cmp_pd(minimum, _mm256_set1_pd(0x1p-900), _CMP_GE_OQ));
    }
    static bool all_zero(D4 x) noexcept { return mask(zeros(x)) == 15; }
    static __m256d either(__m256d a, __m256d b) noexcept { return _mm256_or_pd(a, b); }
    static D4 choose(__m256d m, D4 a, D4 b) noexcept { return backend::avx2::select(m, a, b); }
    static unsigned invalid_axis(D4 a, D4 b, D4 c) noexcept {
        const auto finite = [](D4 x) {
            return _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(std::numeric_limits<double>::infinity()),
                                 _CMP_LT_OQ);
        };
        return 15 ^ mask(_mm256_and_pd(finite(a), _mm256_and_pd(finite(b), finite(c))));
    }
    template <int Guard> static unsigned narrow(D4 x) noexcept {
        const auto v = magnitude(x);
        const auto low = _mm256_andnot_pd(zeros(x), _mm256_cmp_pd(v, _mm256_set1_pd(0x1p-126), _CMP_NGE_UQ));
        const auto high = _mm256_cmp_pd(v, _mm256_set1_pd(0x1p556), _CMP_NLT_UQ);
        const auto tail = _mm256_and_si256(_mm256_castpd_si256(v), _mm256_set1_epi64x((1 << 29) - 1));
        __m256i close_to_half;
        if constexpr (!Guard)
            close_to_half = _mm256_cmpeq_epi64(tail, _mm256_set1_epi64x(1 << 28));
        else {
            const auto diff = _mm256_abs_epi32(_mm256_sub_epi32(tail, _mm256_set1_epi64x(1 << 28)));
            close_to_half = _mm256_cmpgt_epi64(_mm256_set1_epi64x(Guard + 1), diff);
        }
        return _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(low, high), _mm256_castsi256_pd(close_to_half)));
    }
    static unsigned outside(Packet x, Packet y) noexcept {
        const auto a = magnitude(x.real), b = magnitude(x.imag), c = magnitude(y.real), d = magnitude(y.imag);
        const auto lo = _mm256_min_pd(_mm256_min_pd(a, b), _mm256_min_pd(c, d));
        const auto hi = _mm256_max_pd(_mm256_max_pd(a, b), _mm256_max_pd(c, d));
        const auto small = _mm256_cmp_pd(lo, _mm256_set1_pd(0x1p-200), _CMP_NGE_UQ);
        const auto large = _mm256_cmp_pd(hi, _mm256_set1_pd(0x1p200), _CMP_NLE_UQ);
        return _mm256_movemask_pd(_mm256_or_pd(small, large));
    }
    template <bool Division> static unsigned mismatch(numeric::Split<D4> r, numeric::Split<D4> i) noexcept {
        const auto valid = _mm256_and_pd(_mm256_cmp_pd(r.hi.v, r.lo.v, _CMP_EQ_OQ),
                                         _mm256_cmp_pd(i.hi.v, i.lo.v, _CMP_EQ_OQ));
        if constexpr (!Division)
            return _mm256_movemask_pd(valid) ^ 15;
        else {
            const auto zero = _mm256_cmp_pd(_mm256_min_pd(magnitude(r.hi), magnitude(i.hi)),
                                            _mm256_setzero_pd(), _CMP_EQ_OQ);
            return _mm256_movemask_pd(_mm256_andnot_pd(zero, valid)) ^ 15;
        }
    }
};
} // namespace

template <backend::Op Kind, ComplexScalar T>
std::size_t precise256(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t first,
                       std::size_t count) noexcept {
    return ComplexPrecision<Four, Kind, T>::run(x, y, out, first, count);
}

template std::size_t precise256<backend::Op::multiply>(VectorView<Complex<float>>, VectorView<Complex<float>>,
                                                       std::span<Complex<float>>, std::size_t,
                                                       std::size_t) noexcept;
template std::size_t precise256<backend::Op::divide>(VectorView<Complex<float>>, VectorView<Complex<float>>,
                                                     std::span<Complex<float>>, std::size_t,
                                                     std::size_t) noexcept;
template std::size_t precise256<backend::Op::multiply>(VectorView<Complex<double>>,
                                                       VectorView<Complex<double>>,
                                                       std::span<Complex<double>>, std::size_t,
                                                       std::size_t) noexcept;
template std::size_t precise256<backend::Op::divide>(VectorView<Complex<double>>, VectorView<Complex<double>>,
                                                     std::span<Complex<double>>, std::size_t,
                                                     std::size_t) noexcept;
} // namespace radix::arithmetic::detail
