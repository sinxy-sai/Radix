#include "dispatch.hpp"
#include <radix/elementary/decompose.hpp>
#include <immintrin.h>

namespace radix::backend::avx2 {

template <Real T>
std::size_t ldexp_prefix(VectorView<T> x, VectorView<std::int32_t> exponent, std::span<T> out) noexcept {
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        __m256i v, result;
        unsigned repair;
        if constexpr (std::same_as<T, float>) {
            v = x.size() == 1 ? _mm256_castps_si256(_mm256_set1_ps(x[0]))
                              : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.data() + i));
            const auto shifts =
                exponent.size() == 1
                    ? _mm256_set1_epi32(exponent[0])
                    : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(exponent.data() + i));
            const auto e = _mm256_and_si256(_mm256_srli_epi32(v, 23), _mm256_set1_epi32(255));
            const auto next = _mm256_add_epi32(e, shifts);
            const auto normal = [](__m256i a) {
                return _mm256_and_si256(_mm256_cmpgt_epi32(a, _mm256_setzero_si256()),
                                        _mm256_cmpgt_epi32(_mm256_set1_epi32(255), a));
            };
            const auto ok = _mm256_and_si256(normal(e), normal(next));
            repair = 0xffu ^ _mm256_movemask_ps(_mm256_castsi256_ps(ok));
            result = _mm256_add_epi32(v, _mm256_slli_epi32(shifts, 23));
        } else {
            v = x.size() == 1 ? _mm256_castpd_si256(_mm256_set1_pd(x[0]))
                              : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.data() + i));
            const auto shifts = exponent.size() == 1
                                    ? _mm256_set1_epi64x(exponent[0])
                                    : _mm256_cvtepi32_epi64(_mm_loadu_si128(
                                          reinterpret_cast<const __m128i*>(exponent.data() + i)));
            const auto e = _mm256_and_si256(_mm256_srli_epi64(v, 52), _mm256_set1_epi64x(2047));
            const auto next = _mm256_add_epi64(e, shifts);
            const auto normal = [](__m256i a) {
                return _mm256_and_si256(_mm256_cmpgt_epi64(a, _mm256_setzero_si256()),
                                        _mm256_cmpgt_epi64(_mm256_set1_epi64x(2047), a));
            };
            const auto ok = _mm256_and_si256(normal(e), normal(next));
            repair = 0xfu ^ _mm256_movemask_pd(_mm256_castsi256_pd(ok));
            result = _mm256_add_epi64(v, _mm256_slli_epi64(shifts, 52));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data() + i), result);
        if (repair) {
            // x may be the destination, so repair from the original register.
            alignas(32) T original[lanes];
            _mm256_store_si256(reinterpret_cast<__m256i*>(original), v);
            do {
                const auto lane = std::countr_zero(repair);
                const auto j = i + lane;
                out[j] = elementary::ldexp(original[lane], exponent[exponent.size() == 1 ? 0 : j]);
                repair &= repair - 1;
            } while (repair);
        }
    }
    return end;
}

template std::size_t ldexp_prefix(VectorView<float>, VectorView<std::int32_t>, std::span<float>) noexcept;
template std::size_t ldexp_prefix(VectorView<double>, VectorView<std::int32_t>, std::span<double>) noexcept;

template <Real T>
std::size_t frexp_prefix(VectorView<T> x, std::span<T> fraction, std::span<std::int32_t> exponent) noexcept {
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = x.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.data() + i));
        unsigned fix;
        if constexpr (std::same_as<T, float>) {
            const auto e = _mm256_and_si256(_mm256_srli_epi32(v, 23), _mm256_set1_epi32(255));
            const auto m = _mm256_andnot_si256(_mm256_set1_epi32(0x7f800000), v);
            const auto f = _mm256_or_si256(m, _mm256_set1_epi32(126 << 23));
            _mm256_storeu_ps(fraction.data() + i, _mm256_castsi256_ps(f));
            const auto exp = _mm256_sub_epi32(e, _mm256_set1_epi32(126));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(exponent.data() + i), exp);
            const auto special = _mm256_or_si256(_mm256_cmpeq_epi32(e, _mm256_setzero_si256()),
                                                 _mm256_cmpeq_epi32(e, _mm256_set1_epi32(255)));
            fix = _mm256_movemask_ps(_mm256_castsi256_ps(special));
        } else {
            const auto e = _mm256_and_si256(_mm256_srli_epi64(v, 52), _mm256_set1_epi64x(2047));
            const auto m = _mm256_andnot_si256(_mm256_set1_epi64x(0x7ff0000000000000LL), v);
            const auto f = _mm256_or_si256(m, _mm256_set1_epi64x(1022LL << 52));
            _mm256_storeu_pd(fraction.data() + i, _mm256_castsi256_pd(f));
            const auto exp = _mm256_sub_epi64(e, _mm256_set1_epi64x(1022));
            const auto packed = _mm256_permutevar8x32_epi32(exp, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(exponent.data() + i), _mm256_castsi256_si128(packed));
            const auto special = _mm256_or_si256(_mm256_cmpeq_epi64(e, _mm256_setzero_si256()),
                                                 _mm256_cmpeq_epi64(e, _mm256_set1_epi64x(2047)));
            fix = _mm256_movemask_pd(_mm256_castsi256_pd(special));
        }
        if (fix) {
            alignas(32) T original[lanes];
            _mm256_store_si256(reinterpret_cast<__m256i*>(original), v);
            do {
                const auto lane = std::countr_zero(fix);
                const auto [m, e] = elementary::frexp(original[lane]);
                fraction[i + lane] = m;
                exponent[i + lane] = e;
                fix &= fix - 1;
            } while (fix);
        }
    }
    return end;
}

template <Real T>
std::size_t modf_prefix(VectorView<T> x, std::span<T> fraction, std::span<T> integral) noexcept {
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = x.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        if constexpr (std::same_as<T, float>) {
            const auto v = _mm256_loadu_ps(x.data() + i);
            const auto w = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const auto mask = _mm256_cmp_ps(v, w, _CMP_EQ_OQ);
            const auto f = _mm256_sub_ps(_mm256_andnot_ps(mask, v), _mm256_andnot_ps(mask, w));
            _mm256_storeu_ps(integral.data() + i, w);
            _mm256_storeu_ps(fraction.data() + i, _mm256_or_ps(f, _mm256_and_ps(v, _mm256_set1_ps(-0.f))));
        } else {
            const auto v = _mm256_loadu_pd(x.data() + i);
            const auto w = _mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const auto mask = _mm256_cmp_pd(v, w, _CMP_EQ_OQ);
            const auto f = _mm256_sub_pd(_mm256_andnot_pd(mask, v), _mm256_andnot_pd(mask, w));
            _mm256_storeu_pd(integral.data() + i, w);
            _mm256_storeu_pd(fraction.data() + i, _mm256_or_pd(f, _mm256_and_pd(v, _mm256_set1_pd(-0.))));
        }
    }
    return end;
}

template std::size_t frexp_prefix(VectorView<float>, std::span<float>, std::span<std::int32_t>) noexcept;
template std::size_t frexp_prefix(VectorView<double>, std::span<double>, std::span<std::int32_t>) noexcept;
template std::size_t modf_prefix(VectorView<float>, std::span<float>, std::span<float>) noexcept;
template std::size_t modf_prefix(VectorView<double>, std::span<double>, std::span<double>) noexcept;

} // namespace radix::backend::avx2
