#define RADIX_SIMD_512
#include "registers.hpp"
#include "linalg/kernels/rounding.hpp"

#include <bit>
#include <limits>

namespace radix::linalg::detail::simd {

std::uint64_t narrow512(const double* h, float* out, std::size_t width, double bound) noexcept {
    const auto radius = _mm512_set1_pd(bound);
    std::uint64_t mask = 0;
    for (std::size_t j = 0; j < width; j += 8) {
        const auto x = _mm512_load_pd(h + j);
        mask |= static_cast<std::uint64_t>(narrow_interval(x, radius, out + j)) << j;
    }
    return mask;
}

namespace {
inline __m512i widen(double* dst, const float* src, __m512i& peak) noexcept {
    const auto x = _mm512_cvtps_pd(_mm256_loadu_ps(src));
    _mm512_store_pd(dst, x);
    const auto mag = _mm512_and_si512(_mm512_castpd_si512(x), _mm512_set1_epi64(0x7fffffffffffffffLL));
    peak = _mm512_max_epu64(peak, mag);
    return mag;
}
}  // namespace

// The common eight-row case widens once. Unsigned comparisons retain
// a NaN as the largest absolute encoding even when later rows are finite.
RowRange rows512(double* dst, std::size_t stride, const float* src, std::size_t pitch,
                 std::size_t depth) noexcept {
    auto peak = _mm512_setzero_si512();
    double largest = 0.;
    for (std::size_t i = 0; i < 8; ++i) {
        auto sum = _mm512_setzero_pd();
        for (std::size_t j = 0; j < depth; j += 8) {
            const auto mag = widen(dst + i * stride + j, src + i * pitch + j, peak);
            sum = _mm512_add_pd(sum, _mm512_castsi512_pd(mag));
        }
        largest = std::max(largest, _mm512_reduce_add_pd(sum));
    }
    return {std::bit_cast<double>(_mm512_reduce_max_epu64(peak)), largest};
}

double pack512(double* dst, const float* src, std::size_t stride, std::size_t depth, bool two) noexcept {
    auto a = _mm512_setzero_si512(), b = a, c = a, d = a;
    for (std::size_t i = 0; i < depth; ++i) {
        const auto* x = src + i * stride;
        auto* y = dst + i * panel_cols;
        widen(y, x, a);
        widen(y + 8, x + 8, b);
        if (two) {
            y += depth * panel_cols;
            widen(y, x + 16, c);
            widen(y + 8, x + 24, d);
        }
    }
    const auto peak = _mm512_max_epu64(_mm512_max_epu64(a, b), _mm512_max_epu64(c, d));
    return std::bit_cast<double>(_mm512_reduce_max_epu64(peak));
}

// Round the low-part interval outwards, then add the exact unbiased
// head in round-to-nearest. Only ambiguous lanes need the original dot.
std::uint64_t finish512(const double* h, const double* l, double* out, std::size_t width,
                        double bias, double bound) noexcept {
    const auto radius = _mm512_set1_pd(bound);
    const auto offset = _mm512_set1_pd(bias);
    std::uint64_t mask = 0;
    for (std::size_t j = 0; j < width; j += 8) {
        const auto head = _mm512_sub_pd(_mm512_loadu_pd(h + j), offset);
        const auto low = _mm512_loadu_pd(l + j);
        mask |= static_cast<std::uint64_t>(merge_interval(head, low, radius, out + j)) << j;
    }
    return mask;
}

// Copy full B panels while validating the whole slab. Unsigned absolute
// encodings order every NaN above infinity, including a NaN in a middle row.
double pack512(double* dst, const double* src, std::size_t stride,
               std::size_t depth, std::size_t rows, bool two) noexcept {
    auto a = _mm512_setzero_si512(), b = a, c = a, d = a;
    const auto copy = [&](double* p, const double* x, __m512i& peak) {
        const auto v = _mm512_loadu_si512(x);
        _mm512_storeu_si512(p, v);
        const auto mag = _mm512_and_si512(v, _mm512_set1_epi64(0x7fffffffffffffffLL));
        peak = _mm512_max_epu64(peak, mag);
    };
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* x = src + i * stride;
        auto* y = dst + i * panel_cols;
        copy(y, x, a);
        copy(y + 8, x + 8, b);
        if (two) {
            y += depth * panel_cols;
            copy(y, x + 16, c);
            copy(y + 8, x + 24, d);
        }
    }
    const auto peak = _mm512_max_epu64(_mm512_max_epu64(a, b), _mm512_max_epu64(c, d));
    const auto bits = _mm512_reduce_max_epu64(peak);
    return bits >= 0x7ff0000000000000ULL ? std::numeric_limits<double>::infinity()
                                        : std::bit_cast<double>(bits);
}

// Check grid membership and compute both eight-column corrections in
// the same pass that packs B. No provisional result survives rejection.
bool unit512(double* dst, const double* src, std::size_t stride, std::size_t k,
             double* high, double* low, double bias) noexcept {
    const auto one = _mm512_set1_pd(1.);
    __mmask8 valid = 0xff;
    auto h0 = _mm512_set1_pd(bias), h1 = h0;
    auto l0 = _mm512_setzero_pd(), l1 = l0;
    const auto load = [&](std::size_t i, std::size_t j) {
        const auto x = _mm512_loadu_pd(src + i * stride + j);
        _mm512_storeu_pd(dst + i * panel_cols + j, x);
        const auto a = _mm512_abs_pd(x);
        const auto y = _mm512_sub_pd(_mm512_add_pd(one, a), one);
        const auto ok = _mm512_cmp_pd_mask(a, one, _CMP_LT_OQ) & _mm512_cmp_pd_mask(a, y, _CMP_EQ_OQ);
        valid &= ok;
        return _mm512_maskz_mov_pd(static_cast<__mmask8>(ok), x);
    };
    const auto step = [](__m512d x, __m512d y, __m512d& h, __m512d& l) {
        const auto t = _mm512_fmadd_pd(x, y, h);
        l = _mm512_add_pd(l, _mm512_fmadd_pd(x, y, _mm512_sub_pd(h, t)));
        h = t;
    };
    for (std::size_t i = 0; i < k; i += 2) {
        const auto x0 = load(i, 0), x1 = load(i, 8);
        const auto y0 = load(i + 1, 0), y1 = load(i + 1, 8);
        step(x0, y0, h0, l0);
        step(x1, y1, h1, l1);
    }
    if (valid != 0xff) return false;
    _mm512_storeu_pd(high, h0);
    _mm512_storeu_pd(high + 8, h1);
    _mm512_storeu_pd(low, l0);
    _mm512_storeu_pd(low + 8, l1);
    return true;
}

void single512(const Block& p) noexcept { panel_kernel<false>(p); }
void grid512(const Block& p) noexcept { panel_kernel<false, true>(p); }
void double512(const Block& p) noexcept { panel_kernel<true>(p); }
void paired512(const Block& p) noexcept { paired_kernel(p); }

}  // namespace radix::linalg::detail::simd
