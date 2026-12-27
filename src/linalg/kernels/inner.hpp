#pragma once

#include "dispatch.hpp"
#include "row_batch.hpp"
#include <radix/linalg/products.hpp>
#include "core/numeric/shift_bound.hpp"
#include "core/numeric/squares.hpp"
#include "core/backend/simd/fp64.hpp"

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// Use the same shifted FMA as GEMM. After removing the bias every lane
// is an integer multiple of ulp(B), and even the sum of the absolute
// high parts is < B/2. All horizontal additions of high parts are exact.
// Accumulation of residuals takes at most k-1 additions on any path.
struct Shifted {
    V high, low;

    explicit Shifted(double bias) : high(splat(bias)), low(splat(0.)) {}

    RADIX_KERNEL_INLINE void add(V a, V b) noexcept {
        const V next = madd(a, b, high);
        low = plus(low, madd(a, b, minus(high, next)));
        high = next;
    }
};

// Four independent chains, including the zero-filled last packet.
// Any high or low lane sees at most ceil(n / (4*lanes)) updates.
template <Real T, class Chain, class Add>
RADIX_KERNEL_INLINE void square_packets(VectorView<T> x, Chain& a, Chain& b, Chain& c, Chain& d,
                                        const Add& add) noexcept {
    constexpr auto step = 4 * lanes;
    const auto n = x.size();
    std::size_t i = 0;
    for (; i + step <= n; i += step) {
        add(a, unaligned(x.data() + i));
        add(b, unaligned(x.data() + i + lanes));
        add(c, unaligned(x.data() + i + 2 * lanes));
        add(d, unaligned(x.data() + i + 3 * lanes));
    }
    const auto finish = [&](Chain& lane) {
        if (i >= n) return;
        add(lane, i + lanes <= n ? unaligned(x.data() + i) : partial(x.data() + i, n - i));
        i += lanes;
    };
    finish(a);
    finish(b);
    finish(c);
    finish(d);
}

RADIX_KERNEL_INLINE double float_squares(VectorView<float> x) noexcept {
    V a = splat(0.), b = a, c = a, d = a;
    square_packets(x, a, b, c, d, [](V& sum, V value) { sum = madd(value, value, sum); });
    return horizontal(plus(plus(a, b), plus(c, d)));
}

RADIX_KERNEL_INLINE float float_norm(VectorView<float> x) noexcept {
    // At most 256 multiply-adds per chain and five horizontal folds.
    // Widening the inputs makes every product exact before accumulation.
    const auto root = std::sqrt(float_squares(x));
    const auto a = static_cast<float>(root * (1. - 0x1p-42));
    const auto b = static_cast<float>(root * (1. + 0x1p-42));
    if (a == b) return a;
    return numeric::exact_norm<float>(x.size(), [&](std::size_t i) { return x[i]; });
}

RADIX_KERNEL_INLINE numeric::ShiftBound square_bias(VectorView<double> x) noexcept {
    const auto first = x.size() < lanes ? partial(x.data(), x.size()) : unaligned(x.data());
    const auto sample = peak_lane(absolute(first));
    const auto e = int(std::bit_cast<std::uint64_t>(sample) >> 52) - 1023;
    const auto power = e == -1023 ? 19 : std::clamp(2 * e + 16, -880, 990);
    const auto bias = std::bit_cast<double>((std::uint64_t(power + 1023) << 52) | (std::uint64_t{1} << 51));
    // Each residual is at most one unit of roundoff times bias.
    // Include the packet chain, a partial update and all horizontal folds.
    const double chain = double(x.size() / (4 * lanes) + 9);
    return {bias, bias * (double(x.size()) * chain * 0x1p-106)};
}

RADIX_KERNEL_INLINE Accumulator<double> double_squares(VectorView<double> x, double peak) noexcept {
    const auto guard = peak ? numeric::ShiftBound::make(peak * peak, x.size()) : square_bias(x);
    Shifted a(guard.bias), b(guard.bias), c(guard.bias), d(guard.bias);
    square_packets(x, a, b, c, d, [](Shifted& sum, V value) { sum.add(value, value); });
    const V bias = splat(guard.bias);
    if (!peak) {
        // Squared terms are nonnegative. The last high bounds every
        // prefix, so checking once also certifies the residuals. Keeping
        // four leading bits fixed leaves <2^48 grid units per lane.
        V changes = splat(0.);
        changes = record_changes(changes, a.high, bias);
        changes = record_changes(changes, b.high, bias);
        changes = record_changes(changes, c.high, bias);
        changes = record_changes(changes, d.high, bias);
        if (escaped<4>(changes))
            return Accumulator<double>::bounded(std::numeric_limits<double>::infinity(), 0., 0.);
    }
    const auto ab = plus(minus(a.high, bias), minus(b.high, bias));
    const auto cd = plus(minus(c.high, bias), minus(d.high, bias));
    const double h = horizontal(plus(ab, cd));
    const double l = horizontal(plus(plus(a.low, b.low), plus(c.low, d.low)));
    return Accumulator<double>::bounded(h, l, guard.bound);
}

template <Real T> Accumulator<double> square_block(VectorView<T> x, double peak) noexcept {
    if constexpr (std::same_as<T, float>)
        return Accumulator<double>::bounded(float_squares(x), 0., 0.);
    else
        return double_squares(x, peak);
}

template <Real T> Accumulator<double> fast_squares(VectorView<T> x, double peak) noexcept {
    // Keep the bias and its error bound local for long norm reductions.
    constexpr std::size_t limit = norm_block;
    if (x.size() <= limit) return square_block<T>(x, peak);
    Accumulator<double> total;
    for (std::size_t offset = 0; offset < x.size(); offset += limit)
        total.merge(square_block<T>(x.subspan(offset, std::min(limit, x.size() - offset)), peak));
    return total;
}

template <Real T> struct DotRow : Shifted {
    using Shifted::Shifted;

    RADIX_KERNEL_INLINE void update(V a, V b) noexcept {
        if constexpr (std::same_as<T, float>) {
            high = madd(a, b, high);
            low = madd(absolute(a), absolute(b), low);
        } else {
            add(a, b);
        }
    }

    T finish(const T* row, VectorView<T> x, std::size_t end, numeric::ShiftBound guard) const {
        const double h = horizontal(std::same_as<T, float> ? high : minus(high, splat(guard.bias)));
        const double l = horizontal(low);
        // For float, low accumulates the magnitudes of exact products.
        // Include horizontal folds and the rounding of the magnitude sum.
        const auto bound = std::same_as<T, float> ? l * (double(end / lanes + 4) * 0x1p-51) : guard.bound;
        auto sum = Accumulator<T>::bounded(h, std::same_as<T, float> ? 0. : l, bound);
        for (auto k = end; k < x.size(); ++k) sum.product(row[k], x[k]);
        return sum.finish(x.size(), [&](std::size_t k) { return std::pair{row[k], x[k]}; });
    }
};

template <Real T>
void rows(MatrixView<T> a, VectorView<T> x, T* out, std::size_t begin, std::size_t end, double measure) {
    const auto count = x.size() / lanes * lanes;
    const auto stride = a.row_stride();
    auto i = batch_rows(a, x, out, begin, end, measure);
    for (; i + 4 <= end; i += 4) {
        const auto* p = a.row(i).data();
        numeric::ShiftBound guard{};
        if constexpr (std::same_as<T, double>) {
            // Only the complete vectors use shifted arithmetic. Scalar
            // tails use Accumulator::product and its own exponent guard.
            V p0 = splat(0.), p1 = p0, p2 = p0, p3 = p0;
            for (std::size_t k = 0; k < count; k += lanes) {
                // MAXPD returns operand two on unordered inputs. A NaN
                // must not erase a finite peak used by other rows.
                p0 = greater(absolute(unaligned(p + k)), p0);
                p1 = greater(absolute(unaligned(p + stride + k)), p1);
                p2 = greater(absolute(unaligned(p + 2 * stride + k)), p2);
                p3 = greater(absolute(unaligned(p + 3 * stride + k)), p3);
            }
            const auto m = peak_lane(greater(greater(p0, p1), greater(p2, p3)));
            if (!(m >= 0x1p-450 && m <= 0x1p450)) {
                for (auto j = i; j < i + 4; ++j) out[j] = linalg::dot(a.row(j), x);
                continue;
            }
            guard = numeric::ShiftBound::make(m * measure, count);
        }
        DotRow<T> r0(guard.bias), r1(guard.bias), r2(guard.bias), r3(guard.bias);
        for (std::size_t k = 0; k < count; k += lanes) {
            const V y = unaligned(x.data() + k);
            r0.update(unaligned(p + k), y);
            r1.update(unaligned(p + stride + k), y);
            r2.update(unaligned(p + 2 * stride + k), y);
            r3.update(unaligned(p + 3 * stride + k), y);
        }
        out[i] = r0.finish(p, x, count, guard);
        out[i + 1] = r1.finish(p + stride, x, count, guard);
        out[i + 2] = r2.finish(p + 2 * stride, x, count, guard);
        out[i + 3] = r3.finish(p + 3 * stride, x, count, guard);
    }
    for (; i < end; ++i) out[i] = linalg::dot(a.row(i), x);
}

} // namespace
} // namespace radix::linalg::detail::simd
