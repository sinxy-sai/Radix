#pragma once

#include "dispatch.hpp"

namespace radix::linalg::detail {

// The product of two binary32 inputs is exact in binary64. Scale bounds
// the magnitude seen by each layer of additions, summed over the lanes.
struct FloatEstimate {
    double total{}, scale{};

    // The longest path has at most n/16 full updates, three extra packets,
    // one bias removal, four horizontal folds, and three scalar additions.
    // Allow for rounding both endpoints, division and the scale itself.
    double radius(std::size_t n) const noexcept { return scale * (double(n / 16 + 16) * 0x1.2p-53); }

    [[nodiscard]] RADIX_KERNEL_INLINE std::optional<float> rounded(double error,
                                                                   double divisor) const noexcept {
        const auto lo = static_cast<float>((total - error) / divisor);
        const auto hi = static_cast<float>((total + error) / divisor);
        if (std::bit_cast<std::uint32_t>(lo) == std::bit_cast<std::uint32_t>(hi) && radix::detail::is_finite(scale))
            return lo;
        return std::nullopt;
    }

    // A binary32 term at least this large is a multiple of a power
    // of two above scale*2^-52. Even 2*scale then fits in 53 bits.
    double grid_threshold() const noexcept { return scale * 0x1p-28; }
};

template <VectorOp Op>
RADIX_KERNEL_INLINE std::optional<float> short_float(VectorView<float> a, VectorView<float> b) noexcept {
    constexpr bool dot = Op == VectorOp::dot;
    FloatEstimate s;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double term = dot ? double(a[i]) * b[i] : a[i];
        s.total += term;
        s.scale += std::abs(term);
    }
    // At most 15 additions, followed by the optional division.
    const double divisor = Op == VectorOp::mean ? double(a.size()) : 1.;
    if (auto r = s.rounded(s.scale * 0x1p-48, divisor)) return r;
    if constexpr (!dot) {
        if (radix::detail::is_finite(s.scale) && (Op == VectorOp::sum || std::has_single_bit(a.size()))) {
            const double small = s.grid_threshold();
            for (float x : a)
                if (x && std::abs(x) < small) return std::nullopt;
            return static_cast<float>(s.total / divisor);
        }
    }
    return std::nullopt;
}

// A complete binary tree needs two folds for <=4 inputs, three for <=8.
// Each pair keeps the rounding error. Check the two additions of low
// parts on a merge before treating the result as an exact two-word sum.
using SumPair = numeric::Split<double>;

RADIX_KERNEL_INLINE SumPair combine(SumPair x, SumPair y, bool& lost) noexcept {
    const auto high = numeric::sum(x.hi, y.hi);
    const auto low = numeric::sum(x.lo, y.lo);
    const auto tail = numeric::sum(high.lo, low.hi);
    lost = lost || low.lo != 0. || tail.lo != 0.;
    return {high.hi, tail.hi};
}

template <VectorOp Op> RADIX_KERNEL_INLINE std::optional<double> short_double(VectorView<double> x) noexcept {
    const auto n = x.size();
    bool lost = false;
    auto top = combine(numeric::sum(x[0], x[1]), numeric::sum(x[2], n >= 4 ? x[3] : 0.), lost);
    if (n > 4) {
        const auto a = numeric::sum(x[4], n >= 6 ? x[5] : 0.);
        const auto b = numeric::sum(n >= 7 ? x[6] : 0., n == 8 ? x[7] : 0.);
        top = combine(top, combine(a, b, lost), lost);
    }
    if (lost) return std::nullopt;
    if constexpr (Op == VectorOp::sum) {
        const double value = top.hi + top.lo;
        if (radix::detail::is_finite(value)) return value;
        return std::nullopt;
    }
    return Accumulator<double>::bounded(top.hi, top.lo, 0.).certified_mean(n);
}

} // namespace radix::linalg::detail
