#include "fixed.hpp"
#include "core/backend/compensated.hpp"

namespace radix::linalg::detail::simd {
namespace {

struct DigitSum {
    __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();

    template<bool Left, bool Right>
    RADIX_KERNEL_INLINE void update(const double* row, std::size_t t, __m512i b, __m512i upper) noexcept {
        const auto* addr = reinterpret_cast<const unsigned char*>(row) + (Left ? 8 : 4) * t;
        const auto a = _mm512_broadcastd_epi32(_mm_loadu_si32(addr));
        lo = _mm512_dpwssd_epi32(lo, a, b);
        if constexpr (Left)
            hi = _mm512_dpwssd_epi32(hi, _mm512_broadcastd_epi32(_mm_loadu_si32(addr + 4)), b);
        if constexpr (Right) hi = _mm512_dpwssd_epi32(hi, a, upper);
    }

    template<bool Split>
    RADIX_KERNEL_INLINE void store(const Block& p, std::size_t row) const noexcept {
        auto* dst = p.high + row * nc;
        auto x = _mm512_cvtepi32_pd(_mm512_castsi512_si256(lo));
        auto y = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(lo, 1));
        if constexpr (Split) {
            const auto scale = _mm512_set1_pd(p.digit_scale);
            x = _mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(hi)), scale, x);
            y = _mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(hi, 1)), scale, y);
        }
        if (!p.first) {
            x = _mm512_add_pd(x, _mm512_load_pd(dst));
            y = _mm512_add_pd(y, _mm512_load_pd(dst + 8));
        }
        _mm512_store_pd(dst, x);
        _mm512_store_pd(dst + 8, y);
    }
};

// All packed coefficients are signed 16-bit integers. Each B vector
// contains sixteen pairs from two adjacent rows, one pair per column.
// Keep eight named registers to avoid a stack clear on MSVC.
template<bool Left, bool Right>
void integer_kernel(const Block& p) noexcept {
    static_assert(!Left || !Right);
    for (std::size_t i = 0; i < p.rows; i += 8) {
        DigitSum h0, h1, h2, h3, h4, h5, h6, h7;
        const auto* a = p.a + i * p.stride;
        const auto* b = reinterpret_cast<const unsigned char*>(p.b);
        for (std::size_t t = 0; t < p.depth / 2; ++t) {
            const auto* ptr = b + t * (Right ? 128 : 64);
            const auto pair = _mm512_load_si512(ptr);
            const auto upper = Right ? _mm512_load_si512(ptr + 64) : _mm512_setzero_si512();
            h0.update<Left, Right>(a, t, pair, upper);
            h1.update<Left, Right>(a + p.stride, t, pair, upper);
            h2.update<Left, Right>(a + 2 * p.stride, t, pair, upper);
            h3.update<Left, Right>(a + 3 * p.stride, t, pair, upper);
            h4.update<Left, Right>(a + 4 * p.stride, t, pair, upper);
            h5.update<Left, Right>(a + 5 * p.stride, t, pair, upper);
            h6.update<Left, Right>(a + 6 * p.stride, t, pair, upper);
            h7.update<Left, Right>(a + 7 * p.stride, t, pair, upper);
        }
        // Integer prefixes fit exactly in binary64. The caller restores
        // both powers of two once, after the final depth block.
        constexpr bool split = Left || Right;
        h0.store<split>(p, i);
        h1.store<split>(p, i + 1);
        h2.store<split>(p, i + 2);
        h3.store<split>(p, i + 3);
        h4.store<split>(p, i + 4);
        h5.store<split>(p, i + 5);
        h6.store<split>(p, i + 6);
        h7.store<split>(p, i + 7);
    }
}

}  // namespace

void fixed512(const Block& p) noexcept { integer_kernel<false, false>(p); }
void fixed_left512(const Block& p) noexcept { integer_kernel<true, false>(p); }
void fixed_right512(const Block& p) noexcept { integer_kernel<false, true>(p); }

}  // namespace radix::linalg::detail::simd
