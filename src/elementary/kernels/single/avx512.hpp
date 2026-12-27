#pragma once

#include "batch.hpp"
#include "elementary/tables/scalar_tables.hpp"
#include <immintrin.h>
#include <limits>
#include <utility>

namespace radix::backend::avx512 {

struct D8 {
    __m512d value;
    D8(__m512d x) noexcept : value(x) {}
    D8(double x) noexcept : value(_mm512_set1_pd(x)) {}
    friend D8 operator+(D8 a, D8 b) noexcept { return _mm512_add_pd(a.value, b.value); }
    friend D8 operator-(D8 a, D8 b) noexcept { return _mm512_sub_pd(a.value, b.value); }
    friend D8 operator*(D8 a, D8 b) noexcept { return _mm512_mul_pd(a.value, b.value); }
    friend D8 operator/(D8 a, D8 b) noexcept { return _mm512_div_pd(a.value, b.value); }
    static D8 madd(D8 a, D8 b, D8 d) noexcept { return _mm512_fmadd_pd(a.value, b.value, d.value); }
};

struct alignas(64) LogTable {
    std::array<double, 16> inverse, base;
};

// Both sides of 1 use a power of two, so e + base is exactly zero.
inline constexpr auto logarithms = [] {
    LogTable out{};
    for (int j = 0; j < 16; ++j) {
        const int i = j == 0 ? 0 : j == 15 ? 1023 : 64 * j + 32;
        out.inverse[j] = scalar::inverse[i];
        out.base[j] = scalar::binary[i] + scalar::binary_low[i];
    }
    return out;
}();

struct Float8 {
    using Vector = D8;
    static constexpr bool fused = true;
    using Mask = __mmask8;
    static constexpr unsigned width = 8;

    static D8 madd(D8 a, D8 b, D8 d) noexcept { return D8::madd(a, b, d); }
    template <bool Broadcast> static D8 load(VectorView<float> data, std::size_t i) noexcept {
        if constexpr (Broadcast) {
            if (data.size() == 1) return static_cast<double>(data[0]);
        }
        return _mm512_cvtps_pd(_mm256_loadu_ps(data.data() + i));
    }
    static D8 abs(D8 x) noexcept { return _mm512_abs_pd(x.value); }
    static D8 sqrt(D8 x) noexcept { return _mm512_sqrt_pd(x.value); }
    static D8 maximum(D8 a, D8 b) noexcept { return _mm512_max_pd(a.value, b.value); }
    static D8 minimum(D8 a, D8 b) noexcept { return _mm512_min_pd(a.value, b.value); }
    static Mask less(D8 a, D8 b) noexcept { return _mm512_cmp_pd_mask(a.value, b.value, _CMP_LT_OQ); }
    static D8 parity(D8 v, D8 code) noexcept {
        const auto sign = _mm512_slli_epi64(_mm512_castpd_si512(code.value), 63);
        return _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v.value), sign));
    }
    static D8 choose(Mask m, D8 a, D8 b) noexcept { return _mm512_mask_mov_pd(b.value, m, a.value); }
    static Mask both(Mask m, Mask n) noexcept { return m & n; }
    static Mask equal_zero(D8 x) noexcept {
        return _mm512_cmp_pd_mask(x.value, _mm512_setzero_pd(), _CMP_EQ_OQ);
    }
    static Mask positive(D8 x) noexcept {
        const auto code = _mm512_sub_epi64(_mm512_castpd_si512(x.value), _mm512_set1_epi64(1));
        return _mm512_cmplt_epu64_mask(code, _mm512_set1_epi64(0x7fefffffffffffffLL));
    }
    static Mask bounded(D8 x, double limit) noexcept {
        return _mm512_cmp_pd_mask(_mm512_abs_pd(x.value), _mm512_set1_pd(limit), _CMP_LE_OQ);
    }
    static D8 with_sign(D8 v, D8 x) noexcept {
        const auto sign = _mm512_castpd_si512(_mm512_set1_pd(-0.));
        return _mm512_castsi512_pd(_mm512_ternarylogic_epi64(sign, _mm512_castpd_si512(x.value),
                                                             _mm512_castpd_si512(v.value), 0xca));
    }

    template <Op K> static RADIX_KERNEL_INLINE D8 logarithm(D8 x, D8 arg) noexcept {
        const auto index = _mm512_srli_epi64(_mm512_castpd_si512(arg.value), 48);
        const auto lookup = [index](const auto& values) {
            return _mm512_permutex2var_pd(_mm512_load_pd(values.data()), index,
                                          _mm512_load_pd(values.data() + 8));
        };
        const auto m = _mm512_getmant_pd(arg.value, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
        const D8 e = _mm512_getexp_pd(arg.value);
        D8 r = _mm512_fmsub_pd(m, lookup(logarithms.inverse), _mm512_set1_pd(1.));
        if constexpr (K == Op::log1p) r = choose(bounded(x, 0x1p-5), x, r);
        constexpr double scale = exp_constants::inv_ln2;
        constexpr double terms[]{scale,
                                 -scale / 2,
                                 scale / 3,
                                 -scale / 4,
                                 scale / 5,
                                 -scale / 6,
                                 scale / 7,
                                 -scale / 8,
                                 scale * (1. / 9 + 0x1p-8 / 11),
                                 -scale * (1. / 10 + 0x1p-8 / 12)};
        const D8 base = e + D8{lookup(logarithms.base)};
        const D8 v = madd(r, math::polynomial<Float8>(terms, r), base);
        if constexpr (K == Op::log2 || K == Op::pow)
            return v;
        else
            return v * (K == Op::log10 ? math::log10_2 : math::float_exp_ln2);
    }

    static D8 factor(D8 code, D8 k) noexcept {
        const auto heads = _mm512_load_pd(math::eighths.data());
        const auto v = _mm512_permutexvar_pd(_mm512_castpd_si512(code.value), heads);
        return _mm512_scalef_pd(v, k.value);
    }

    static unsigned store(D8 v, double guard, Mask valid, float* out) noexcept {
        return interval(v * (1. - guard), v * (1. + guard), valid, out);
    }

    static unsigned interval(D8 lower, D8 upper, Mask valid, float* out) noexcept {
        const auto lo = _mm512_cvtpd_ps(lower.value);
        const auto hi = _mm512_cvtpd_ps(upper.value);
        const auto same = _mm256_cmpeq_epi32(_mm256_castps_si256(lo), _mm256_castps_si256(hi));
        _mm256_storeu_ps(out, lo);
        return 255 ^ (valid & _mm256_movemask_ps(_mm256_castsi256_ps(same)));
    }
};

} // namespace radix::backend::avx512
