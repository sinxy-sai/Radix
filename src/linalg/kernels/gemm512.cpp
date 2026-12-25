#define RADIX_SIMD_512
#include "registers.hpp"
#include "inner.hpp"

#include <bit>
#include <limits>

namespace radix::linalg::detail::simd {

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
        const auto a = _mm512_sub_round_pd(low, radius, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const auto b = _mm512_add_round_pd(low, radius, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
        const auto lower = _mm512_add_pd(head, a), upper = _mm512_add_pd(head, b);
        _mm512_storeu_pd(out + j, lower);
        const auto diff = _mm512_cmpneq_epi64_mask(_mm512_castpd_si512(lower), _mm512_castpd_si512(upper));
        mask |= static_cast<std::uint64_t>(diff) << j;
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
void grid512(const Block& p) noexcept { panel_kernel<false, false, true>(p); }
void double512(const Block& p) noexcept {
    if (p.depth % 2 == 0) panel_kernel<true, true>(p);
    else panel_kernel<true>(p);
}
void paired512(const Block& p) noexcept { paired_kernel(p); }

template<Real T>
void gemv512(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last, double peak) {
    rows(a, x, out, first, last, peak);
}

template<Real T>
Accumulator<double> norm512(VectorView<T> x, double peak) noexcept {
    if constexpr (std::same_as<T, double>) {
        if (peak == 0.) return fast_squares<T, true>(x, 16.);
    }
    return fast_squares(x, peak);
}

template void gemv512(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void gemv512(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t, double);
template Accumulator<double> norm512(VectorView<float>, double) noexcept;
template Accumulator<double> norm512(VectorView<double>, double) noexcept;

}  // namespace radix::linalg::detail::simd
