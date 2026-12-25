#include "fixed.hpp"

namespace radix::linalg::detail::simd {

// All packed coefficients are signed 16-bit integers. Each B vector
// contains sixteen pairs from two adjacent rows, one pair per column.
// Keep eight named registers to avoid a stack clear on MSVC.
void fixed512(const Block& p) noexcept {
    for (std::size_t i = 0; i < p.rows; i += 8) {
        auto h0 = _mm512_setzero_si512();
        auto h1 = _mm512_setzero_si512();
        auto h2 = _mm512_setzero_si512();
        auto h3 = _mm512_setzero_si512();
        auto h4 = _mm512_setzero_si512();
        auto h5 = _mm512_setzero_si512();
        auto h6 = _mm512_setzero_si512();
        auto h7 = _mm512_setzero_si512();
        const auto* a = p.a + i * p.stride;
        const auto* b = reinterpret_cast<const unsigned char*>(p.b);
        for (std::size_t t = 0; t < p.depth / 2; ++t) {
            const auto pair = _mm512_load_si512(b + t * 64);
            const auto update = [&](const double* src, __m512i x) {
                const auto* addr = reinterpret_cast<const unsigned char*>(src) + 4 * t;
                const auto value = _mm512_broadcastd_epi32(_mm_loadu_si32(addr));
                return _mm512_dpwssd_epi32(x, value, pair);
            };
            h0 = update(a + 0 * p.stride, h0);
            h1 = update(a + 1 * p.stride, h1);
            h2 = update(a + 2 * p.stride, h2);
            h3 = update(a + 3 * p.stride, h3);
            h4 = update(a + 4 * p.stride, h4);
            h5 = update(a + 5 * p.stride, h5);
            h6 = update(a + 6 * p.stride, h6);
            h7 = update(a + 7 * p.stride, h7);
        }
        // Integer prefixes fit exactly in binary64. The caller restores
        // both powers of two once, after the final depth block.
        const auto store = [&](std::size_t r, __m512i sum) {
            auto* dst = p.high + (i + r) * nc;
            auto x = _mm512_cvtepi32_pd(_mm512_castsi512_si256(sum));
            auto y = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(sum, 1));
            if (!p.first) {
                x = _mm512_add_pd(x, _mm512_load_pd(dst));
                y = _mm512_add_pd(y, _mm512_load_pd(dst + 8));
            }
            _mm512_store_pd(dst, x);
            _mm512_store_pd(dst + 8, y);
        };
        store(0, h0);
        store(1, h1);
        store(2, h2);
        store(3, h3);
        store(4, h4);
        store(5, h5);
        store(6, h6);
        store(7, h7);
    }
}

}  // namespace radix::linalg::detail::simd
