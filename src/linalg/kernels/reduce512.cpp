#define RADIX_SIMD_512
#include "inner.hpp"

namespace radix::linalg::detail::simd {
namespace {

// Test the magnitude bound while reading the operands. Keep four
// independent accumulators so each FMA has enough independent work.
template<bool Dot>
Accumulator<double> block(VectorView<double> x, VectorView<double> y) noexcept {
    constexpr std::size_t step = 4 * lanes;
    const auto end = x.size() / step * step;
    // |a|, |b| <= 16. The double path uses a common power-of-two
    // offset. Sum only the de-biased high components horizontally.
    constexpr double bias = Dot ? 0x1.8p19 : 0x1.8p15;
    DotRow<double> a(bias), b(bias), c(bias), d(bias);
    unsigned invalid = 0;
    const auto append = [&](DotRow<double>& acc, std::size_t offset) {
        const V lhs = unaligned(x.data() + offset);
        const V rhs = Dot ? unaligned(y.data() + offset) : splat(1.);
        invalid |= _mm512_cmp_pd_mask(absolute(lhs), splat(16.), _CMP_NLE_UQ);
        if constexpr (Dot) invalid |= _mm512_cmp_pd_mask(absolute(rhs), splat(16.), _CMP_NLE_UQ);
        acc.update(lhs, rhs);
    };
    for (std::size_t i = 0; i < end; i += step) {
        append(a, i);
        append(b, i + lanes);
        append(c, i + 2 * lanes);
        append(d, i + 3 * lanes);
    }
    if (invalid) {
        if constexpr (Dot) return dot(x, y);
        else return sum(x);
    }
    const auto ab = plus(minus(a.high, splat(bias)), minus(b.high, splat(bias)));
    const auto cd = plus(minus(c.high, splat(bias)), minus(d.high, splat(bias)));
    const double h = horizontal(plus(ab, cd));
    const double l = horizontal(plus(plus(a.low, b.low), plus(c.low, d.low)));
    // Each low part crosses at most end/32 + 5 additions, including
    // all folds. Each shifted FMA residual is at most u * (bias/1.5).
    const double chain = static_cast<double>(end / step + 8);
    const double radius = bias * (double(end) * chain * 0x1p-106);
    auto result = Accumulator<double>::bounded(h, l, radius);
    for (auto i = end; i < x.size(); ++i) {
        if constexpr (Dot) result.product(x[i], y[i]);
        else result.add(x[i]);
    }
    return result;
}

}  // namespace

template<bool Dot>
Accumulator<double> reduce512(VectorView<double> x, VectorView<double> y) noexcept {
    constexpr std::size_t limit = 512;
    if (x.size() <= limit) return block<Dot>(x, y);
    Accumulator<double> result;
    for (std::size_t i = 0; i < x.size(); i += limit) {
        const auto n = std::min(limit, x.size() - i);
        result.merge(block<Dot>(x.subspan(i, n), Dot ? y.subspan(i, n) : VectorView<double>{}));
    }
    return result;
}

template Accumulator<double> reduce512<true>(VectorView<double>, VectorView<double>) noexcept;
template Accumulator<double> reduce512<false>(VectorView<double>, VectorView<double>) noexcept;

}  // namespace radix::linalg::detail::simd
