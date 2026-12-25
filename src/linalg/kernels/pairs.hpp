#pragma once

#include "guard.hpp"

#include <bit>
#include <immintrin.h>

namespace radix::linalg::detail::simd {

// For each pair of entries use
//   a0*b0 + a1*b1 = (a0-b1)*(b0-a1) + a0*a1 + b0*b1.
// The two corrections only depend on one row or one column. Store their
// biased, compensated sums once per slab, then seed every output tile.
struct PairFactors {
    double* high;
    double* low;
    double span;
    Guard guard;

    static bool eligible(std::size_t m, std::size_t n, std::size_t k) noexcept {
        return m >= 96 && n >= 96 && k >= 128;
    }

    static PairFactors make(double* data, std::size_t size, double peak,
                            std::size_t k, bool same_sign) noexcept {
        // |input| < U. All partial sums including the row and column
        // corrections have magnitude <= 3*k*U^2. Thus B >= 8*k*U^2 leaves
        // room for rounding, even if every increment has the same sign.
        const auto u = std::scalbn(1., std::ilogb(peak) + 1);
        const auto base = std::scalbn(u * u, static_cast<int>(std::bit_width(k - 1)) + 3);
        const double count = static_cast<double>(k);
        return {data, data + size, same_sign ? u : 2 * u,
                {1.5 * base, base * (count * count * 0x1p-103)}};
    }

    // For |x| below span/2, span-|x| rounds to the span*2^-53 grid.
    // Larger magnitudes already lie on that grid. Every cross difference
    // has magnitude < span, hence uses at most 53 significant bits.
    bool accepts(const double* p, std::size_t n) const noexcept {
        const auto offset = _mm256_set1_pd(span);
        std::size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const auto x = _mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_loadu_pd(p + i));
            const auto rounded = _mm256_sub_pd(offset, _mm256_sub_pd(offset, x));
            if (_mm256_movemask_pd(_mm256_cmp_pd(x, rounded, _CMP_NEQ_UQ))) return false;
        }
        for (; i < n; ++i) {
            const double x = std::abs(p[i]);
            if (span - (span - x) != x) return false;
        }
        return true;
    }

    static void accumulate(__m256d& h, __m256d& l, __m256d x, __m256d y) noexcept {
        const auto t = _mm256_fmadd_pd(x, y, h);
        l = _mm256_add_pd(l, _mm256_fmadd_pd(x, y, _mm256_sub_pd(h, t)));
        h = t;
    }

    // Keep the column bias. All removed row offsets and their horizontal
    // sums are exact multiples of the spacing in the common binade.
    void row(std::size_t i, const double* a, std::size_t k) const noexcept {
        const auto bias = _mm256_set1_pd(guard.bias);
        auto h = bias, l = _mm256_setzero_pd();
        std::size_t t = 0;
        for (; t + 8 <= k; t += 8) {
            const auto x = _mm256_load_pd(a + t), y = _mm256_load_pd(a + t + 4);
            accumulate(h, l, _mm256_unpacklo_pd(x, y), _mm256_unpackhi_pd(x, y));
        }
        for (; t + 1 < k; t += 2)
            accumulate(h, l, _mm256_set_pd(0., 0., 0., a[t]), _mm256_set1_pd(a[t + 1]));
        const auto sum = [](__m256d v) {
            const auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
            return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        };
        high[i] = sum(_mm256_sub_pd(h, bias));
        low[i] = sum(l);
    }

    void panel(std::size_t j, const double* b, std::size_t k) const noexcept {
        for (std::size_t c = 0; c < panel_cols; c += 4) {
            auto h = _mm256_set1_pd(guard.bias), l = _mm256_setzero_pd();
            for (std::size_t t = 0; t + 1 < k; t += 2)
                accumulate(h, l, _mm256_load_pd(b + t * panel_cols + c),
                           _mm256_load_pd(b + (t + 1) * panel_cols + c));
            _mm256_store_pd(high + j + c, h);
            _mm256_store_pd(low + j + c, l);
        }
    }

    void seed(double* h, double* l, std::size_t row, std::size_t col,
              std::size_t rows, std::size_t cols) const noexcept {
        // The microkernel also reads the padding of its last row pair.
        for (std::size_t i = 0; i < rows + (rows % 2); ++i) {
            const auto rh = _mm256_set1_pd(high[row + i]);
            const auto rl = _mm256_set1_pd(low[row + i]);
            for (std::size_t j = 0; j < cols; j += panel_cols) {
                for (std::size_t c = j; c < j + panel_cols; c += 4) {
                    _mm256_store_pd(h + i * nc + c, _mm256_add_pd(rh, _mm256_load_pd(high + col + c)));
                    _mm256_store_pd(l + i * nc + c, _mm256_add_pd(rl, _mm256_load_pd(low + col + c)));
                }
            }
        }
    }
};

}  // namespace radix::linalg::detail::simd
