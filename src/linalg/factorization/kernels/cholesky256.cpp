#include "cholesky.hpp"
#include "linalg/factorization/residual.hpp"

#include <immintrin.h>
#include <bit>

namespace radix::linalg::detail {
namespace {

// One triangular step updates independent columns. Choose a common
// positive bias B >= 8 times the sum of absolute terms. Successive high
// words are within [3B/4,5B/4], so their subtraction is exact. The FMA
// residuals have magnitude <= 2uB and are accumulated separately.
template <int Width>
void block(double* data, std::size_t n, std::size_t k, std::size_t col, __m256d bias, __m256d guard) {
    auto* const row = data + k * n;
    __m256d hi[Width], lo[Width];
    for (int j = 0; j < Width; ++j) {
        const auto rhs = _mm256_loadu_pd(row + col + 4 * j);
        hi[j] = _mm256_add_pd(bias, rhs);
        lo[j] = _mm256_add_pd(_mm256_sub_pd(bias, hi[j]), rhs);
    }
    for (std::size_t t = 0; t < k; ++t) {
        const auto a = _mm256_set1_pd(row[t]);
        for (int j = 0; j < Width; ++j) {
            const auto b = _mm256_loadu_pd(data + t * n + col + 4 * j);
            const auto h = _mm256_fnmadd_pd(a, b, hi[j]);
            const auto e = _mm256_fnmadd_pd(a, b, _mm256_sub_pd(hi[j], h));
            lo[j] = _mm256_add_pd(lo[j], e);
            hi[j] = h;
        }
    }
    const auto pivot = _mm256_set1_pd(row[k]);
    for (int j = 0; j < Width; ++j) {
        auto* const target = row + col + 4 * j;
        const auto main = _mm256_sub_pd(hi[j], bias);
        const auto lower = _mm256_add_pd(main, _mm256_sub_pd(lo[j], guard));
        const auto upper = _mm256_add_pd(main, _mm256_add_pd(lo[j], guard));
        auto retry = static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(lower, upper, _CMP_NEQ_UQ)));
        if (!retry) {
            _mm256_storeu_pd(target, _mm256_div_pd(lower, pivot));
            continue;
        }
        alignas(32) double values[4];
        _mm256_store_pd(values, lower);
        do {
            const auto p = std::countr_zero(retry);
            values[p] = residual(target[p], {row, k}, {data + (col + 4 * j + p) * n, k}, true);
            retry &= retry - 1;
        } while (retry);
        _mm256_storeu_pd(target, _mm256_div_pd(_mm256_load_pd(values), pivot));
    }
}

} // namespace

std::size_t cholesky_row(double* data, std::size_t n, std::size_t row, double bias) {
    const double k = static_cast<double>(row + 1);
    const auto shift = _mm256_set1_pd(bias);
    // k low words, each traversing at most k additions, plus room for
    // computing the endpoints and any products below the subnormal grid.
    const auto guard = _mm256_set1_pd(8 * k * k * 0x1p-106 * bias + 0x1p-975);
    std::size_t j = row + 1;
    for (; j + 12 <= n; j += 12) block<3>(data, n, row, j, shift, guard);
    for (; j + 4 <= n; j += 4) block<1>(data, n, row, j, shift, guard);
    return j;
}

} // namespace radix::linalg::detail
