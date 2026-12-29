#define RADIX_SIMD_512
#include "inner.hpp"

namespace radix::linalg::detail::simd {
namespace {

enum class Terms { sum, dot };

// A sample only selects the scale. Every partial sum is checked below.
// Keep room for both the absolute error bound and subnormal residuals.
RADIX_KERNEL_INLINE double select_scale(double sample) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(sample);
    const auto exponent = static_cast<int>((bits >> 52) & 2047) - 1023;
    const int scale = exponent == -1023 ? 19 : std::clamp(exponent + 14, -880, 990);
    return std::bit_cast<double>((std::uint64_t(scale + 1023) << 52) | (std::uint64_t{0x90} << 44));
}

template <Terms Op>
RADIX_KERNEL_INLINE double initial_bias(VectorView<double> x, VectorView<double> y) noexcept {
    const auto sample = [&](std::size_t i) { return std::abs(Op == Terms::dot ? x[i] * y[i] : x[i]); };
    // Avoid a horizontal peak reduction for a single short block.
    if (x.size() <= double_block) {
        const double edge = std::max(sample(0), sample(x.size() - 1));
        if (edge > 0.) return select_scale(edge);
    }
    const auto peak = [&](std::size_t i) {
        auto v = unaligned(x.data() + i);
        if constexpr (Op == Terms::dot) v = times(v, unaligned(y.data() + i));
        return peak_lane(absolute(v));
    };
    const auto first = peak(0);
    return select_scale(first ? first : peak(x.size() - lanes));
}

// Inputs of magnitude >= B*2^-42 already share a B*2^-94 grid.
// Check smaller terms by rounding on that grid and comparing. On success
// at most 4096 residuals of magnitude <= B*2^-53 fit exactly. Only do this
// extra scan when a rounding boundary is in reach.
RADIX_COLD bool exact_residuals(const double* x, std::size_t n, double bias) noexcept {
    const V threshold = splat(bias * 0x1p-42);
    // An entire group above threshold needs no grid test.
    std::size_t offset = 0;
    for (; offset + 4 * lanes <= n; offset += 4 * lanes) {
        const auto m1 =
            _mm512_min_pd(absolute(unaligned(x + offset)), absolute(unaligned(x + offset + lanes)));
        const auto m2 = _mm512_min_pd(absolute(unaligned(x + offset + 2 * lanes)),
                                      absolute(unaligned(x + offset + 3 * lanes)));
        if (_mm512_cmp_pd_mask(_mm512_min_pd(m1, m2), threshold, _CMP_LT_OQ)) break;
    }
    for (std::size_t i = offset; i < n; i += lanes) {
        const V v = absolute(i + lanes <= n ? unaligned(x + i) : partial(x + i, n - i));
        const auto small = _mm512_cmp_pd_mask(v, threshold, _CMP_LT_OQ);
        if (small) {
            const auto rounded = minus(plus(threshold, v), threshold);
            if (_mm512_mask_cmp_pd_mask(small, v, rounded, _CMP_NEQ_OQ)) return false;
        }
    }
    return true;
}

struct ShiftedTotal {
    double high, low, radius;

    Accumulator<double> bounded() const noexcept { return Accumulator<double>::bounded(high, low, radius); }

    // The uncertainty includes rounding the low word itself. Since
    // |low| <= n * ulp(bias)/2 up to accumulation error, rounding
    // low +/- 4*radius still encloses the true residual. Adding high
    // then rounds both bounds monotonically to binary64.
    template <Terms Op>
    RADIX_KERNEL_INLINE std::optional<double> round_and_refine(VectorView<double> x, double bias) noexcept {
        const double lo = high + (low - 4. * radius);
        const double hi = high + (low + 4. * radius);
        if (std::bit_cast<std::uint64_t>(lo) == std::bit_cast<std::uint64_t>(hi)) return hi;
        if constexpr (Op == Terms::sum) {
            if (exact_residuals(x.data(), x.size(), bias)) {
                radius = 0.;
                return high + low;
            }
        }
        return std::nullopt;
    }
};

template <Terms Op>
RADIX_KERNEL_INLINE bool shifted_result(VectorView<double> x, VectorView<double> y, double bias,
                                        ShiftedTotal& result) noexcept {
    constexpr std::size_t step = 4 * lanes;
    const auto end = x.size() / step * step;
    // Keep three leading fraction bits fixed in every shifted high.
    // The bias is the center of that interval. Each high minus bias is
    // a signed multiple of ulp(bias) of magnitude <= 2^48 in those units.
    // All 32 contributions can therefore be folded exactly in binary64.
    DotRow<double> a(bias), b(bias), c(bias), d(bias);
    const V code = splat(bias);
    V changed = splat(0.);
    const auto append = [&](DotRow<double>& acc, std::size_t offset, std::size_t count = lanes) {
        const auto load = [&](VectorView<double> v) {
            return count == lanes ? unaligned(v.data() + offset) : partial(v.data() + offset, count);
        };
        const V lhs = load(x);
        if constexpr (Op == Terms::dot)
            acc.update(lhs, load(y));
        else
            acc.update(lhs, splat(1.));
        changed = record_changes(changed, acc.high, code);
    };
    for (std::size_t i = 0; i < end; i += step) {
        append(a, i);
        append(b, i + lanes);
        append(c, i + 2 * lanes);
        append(d, i + 3 * lanes);
    }
    // Keep each remaining packet on its own chain. Empty lanes add
    // exact zeros, and no low part sees more than ceil(n / 32) steps.
    if (end != x.size()) {
        auto i = end;
        const auto tail = [&](DotRow<double>& acc) {
            if (i < x.size()) append(acc, i, std::min<std::size_t>(lanes, x.size() - i));
            i += lanes;
        };
        tail(a);
        tail(b);
        tail(c);
        tail(d);
    }
    if (escaped<3>(changed)) return false;
    const auto ab = plus(minus(a.high, splat(bias)), minus(b.high, splat(bias)));
    const auto cd = plus(minus(c.high, splat(bias)), minus(d.high, splat(bias)));
    const double h = horizontal(plus(ab, cd));
    const double l = horizontal(plus(plus(a.low, b.low), plus(c.low, d.low)));
    // Each low part crosses at most ceil(n/32) + 5 additions, including
    // all folds. Each shifted FMA residual is at most u * (bias/1.5).
    const double chain = static_cast<double>(end / step + 9);
    result = {h, l, bias * (static_cast<double>(x.size()) * chain * 0x1p-106)};
    return true;
}

template <Terms Op> Accumulator<double> fallback(VectorView<double> x, VectorView<double> y) noexcept {
    if constexpr (Op == Terms::dot)
        return dot(x, y);
    else
        return sum(x);
}

template <Terms Op>
Accumulator<double> block(VectorView<double> x, VectorView<double> y, double bias) noexcept {
    ShiftedTotal r;
    if (!shifted_result<Op>(x, y, bias, r)) return fallback<Op>(x, y);
    // On an ambiguous sum, carry a zero radius into the merge if
    // the residuals are exact. Keep both words in either case.
    if constexpr (Op == Terms::sum) r.round_and_refine<Op>(x, bias);
    return r.bounded();
}

template <Terms Op> Accumulator<double> checked(VectorView<double> x, VectorView<double> y) noexcept {
    constexpr auto limit = double_block;
    const auto bias = initial_bias<Op>(x, y);
    if (x.size() <= limit) return block<Op>(x, y, bias);
    Accumulator<double> result;
    for (std::size_t i = 0; i < x.size(); i += limit) {
        const auto n = std::min(limit, x.size() - i);
        result.merge(
            block<Op>(x.subspan(i, n), Op == Terms::dot ? y.subspan(i, n) : VectorView<double>{}, bias));
    }
    return result;
}

template <VectorOp Op>
RADIX_COLD double complete(VectorView<double> a, VectorView<double> b, const Accumulator<double>& total) {
    if constexpr (Op == VectorOp::mean)
        return total.finish_mean(a.size(), [&](std::size_t i) { return a[i]; });
    return total.finish(a.size(),
                        [&](std::size_t i) { return std::pair{a[i], Op == VectorOp::dot ? b[i] : 1.}; });
}

} // namespace

template <VectorOp Op> double direct512(VectorView<double> a, VectorView<double> b) {
    constexpr auto kind = Op == VectorOp::dot ? Terms::dot : Terms::sum;
    const double bias = initial_bias<kind>(a, b);
    ShiftedTotal r;
    if (!shifted_result<kind>(a, b, bias, r)) return complete<Op>(a, b, fallback<kind>(a, b));
    if (const auto candidate = r.round_and_refine<kind>(a, bias)) {
        if constexpr (Op == VectorOp::mean) {
            // A power-of-two divisor only shifts the rounding interval
            // while the result stays above the normal/subnormal boundary.
            if (std::has_single_bit(a.size())) {
                const auto mean = *candidate / static_cast<double>(a.size());
                if (std::abs(mean) > std::numeric_limits<double>::min() ||
                    (r.radius == 0. && *candidate == 0.))
                    return mean;
            }
        } else
            return *candidate;
    }
    return complete<Op>(a, b, r.bounded());
}

template double direct512<VectorOp::sum>(VectorView<double>, VectorView<double>);
template double direct512<VectorOp::mean>(VectorView<double>, VectorView<double>);
template double direct512<VectorOp::dot>(VectorView<double>, VectorView<double>);

template <bool Dot> Accumulator<double> reduce512(VectorView<double> x, VectorView<double> y) noexcept {
    if (x.size() < lanes) return Dot ? dot(x, y) : sum(x);
    if constexpr (Dot) {
        if (x.data() == y.data()) {
            const auto result = fast_squares(x, 0.);
            if (!radix::detail::is_finite(result.approximate())) return dot(x, y);
            return result;
        }
        return checked<Terms::dot>(x, y);
    } else {
        return checked<Terms::sum>(x, {});
    }
}

float norm_block512(VectorView<float> x) noexcept {
    return float_norm(x);
}

std::optional<double> norm_block512(VectorView<double> x) noexcept {
    return numeric::rounded_root<double, true>(double_squares(x, 0.), x.size());
}

template <Real T> Accumulator<double> norm512(VectorView<T> x, double peak) noexcept {
    return fast_squares(x, peak);
}

template Accumulator<double> norm512(VectorView<float>, double) noexcept;
template Accumulator<double> norm512(VectorView<double>, double) noexcept;
template Accumulator<double> reduce512<true>(VectorView<double>, VectorView<double>) noexcept;
template Accumulator<double> reduce512<false>(VectorView<double>, VectorView<double>) noexcept;

} // namespace radix::linalg::detail::simd
