#include "exact.hpp"
#include <bit>
#include <immintrin.h>

namespace radix::numeric {

double fused_hypot(double x, double y) noexcept {
    // Two products, their FMA residuals and an ordered FastTwoSum.
    const auto legs = _mm_set_pd(y, x);
    const auto p = _mm_mul_pd(legs, legs);
    const auto q = _mm_unpackhi_pd(p, p);
    const auto sum = _mm_add_sd(p, q);
    const auto rem = _mm_sub_sd(_mm_min_sd(p, q), _mm_sub_sd(sum, _mm_max_sd(p, q)));
    const auto e = _mm_fmsub_pd(legs, legs, p);
    const auto lo = _mm_add_sd(rem, _mm_add_sd(e, _mm_unpackhi_pd(e, e)));
    constexpr auto first = std::bit_cast<std::uint64_t>(0x1p-800);
    constexpr auto last = std::bit_cast<std::uint64_t>(0x1p880);
    if (std::bit_cast<std::uint64_t>(_mm_cvtsd_f64(sum)) - first <= last - first) {
        // Compare both adjacent midpoints in parallel. For neighbor t,
        // 2*S-r*r-t*t differs from 2*(S-midpoint^2) by (r-t)^2/2.
        // The guard covers that term and the rounding of the low parts.
        const auto root = _mm_sqrt_sd(sum, sum);
        const auto r = _mm_unpacklo_pd(root, root);
        const auto neighbors = _mm_add_epi64(_mm_castpd_si128(r), _mm_set_epi64x(-1, 1));
        const auto t = _mm_castsi128_pd(neighbors);
        const auto h = _mm_unpacklo_pd(sum, sum);
        const auto margin = _mm_mul_pd(h, _mm_set1_pd(0x1p-95));
        const auto d = _mm_add_sd(_mm_fnmadd_sd(root, root, sum), _mm_add_sd(lo, lo));
        const auto distances = _mm_add_pd(_mm_unpacklo_pd(d, d), _mm_fnmadd_pd(t, t, h));
        const auto magnitude = _mm_andnot_pd(_mm_set1_pd(-0.), distances);
        if (_mm_movemask_pd(_mm_cmpgt_pd(magnitude, margin)) == 3) {
            // The low lane is negative below the upper midpoint. The
            // high lane is negative only below the lower midpoint.
            const auto upper = _mm_blendv_pd(t, r, distances);
            return _mm_cvtsd_f64(
                _mm_blendv_pd(upper, _mm_unpackhi_pd(t, t), _mm_unpackhi_pd(distances, distances)));
        }
    }
    return exact_hypot(x, y);
}

} // namespace radix::numeric
