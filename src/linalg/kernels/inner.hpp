#pragma once

#include "dispatch.hpp"
#include <radix/linalg.hpp>
#include "guard.hpp"
#include "backend/simd/fp64.hpp"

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

// A fixed number of independent chains breaks the add latency. For
// binary32 the caller checks the rounding interval after the final sqrt.
template<Real T, bool Validate = false>
Accumulator<double> square_block(VectorView<T> x, double peak) noexcept {
    const auto n = x.size();
    constexpr auto step = 4 * lanes;
    std::size_t i = 0;
    Accumulator<double> sum;
    if constexpr (std::same_as<T, float>) {
        V a = splat(0.), b = a, c = a, d = a;
        for (; i + step <= n; i += step) {
            const V p = unaligned(x.data() + i), q = unaligned(x.data() + i + lanes);
            const V r = unaligned(x.data() + i + 2 * lanes), s = unaligned(x.data() + i + 3 * lanes);
            a = madd(p, p, a);
            b = madd(q, q, b);
            c = madd(r, r, c);
            d = madd(s, s, d);
        }
        sum.add(horizontal(plus(plus(a, b), plus(c, d))));
    } else {
        const auto guard = Guard::make<double>(peak * peak, n);
        Shifted a(guard.bias), b(guard.bias), c(guard.bias), d(guard.bias);
        V largest = splat(0.);
        for (; i + step <= n; i += step) {
            const V p = unaligned(x.data() + i), q = unaligned(x.data() + i + lanes);
            const V r = unaligned(x.data() + i + 2 * lanes), s = unaligned(x.data() + i + 3 * lanes);
            if constexpr (Validate) {
                const auto pq = greater(absolute(p), absolute(q));
                const auto rs = greater(absolute(r), absolute(s));
                largest = greater(greater(pq, rs), largest);
            }
            a.add(p, p);
            b.add(q, q);
            c.add(r, r);
            d.add(s, s);
        }
        // A NaN in the input also makes the square sum nonfinite.
        if constexpr (Validate)
            if (peak_lane(largest) > peak)
                return Accumulator<double>::bounded(std::numeric_limits<double>::infinity(), 0., 0.);
        const V bias = splat(guard.bias);
        const V ab = plus(minus(a.high, bias), minus(b.high, bias));
        const V cd = plus(minus(c.high, bias), minus(d.high, bias));
        const double h = horizontal(plus(ab, cd));
        const double l = horizontal(plus(plus(a.low, b.low), plus(c.low, d.low)));
        sum = Accumulator<double>::bounded(h, l, guard.bound);
    }
    for (; i < n; ++i) sum.product(x[i], x[i]);
    return sum;
}

template<Real T, bool Validate = false>
Accumulator<double> fast_squares(VectorView<T> x, double peak) noexcept {
    // Keep the bias and its error bound local for long norm reductions.
    constexpr std::size_t limit = 4096;
    if (x.size() <= limit) return square_block<T, Validate>(x, peak);
    Accumulator<double> total;
    for (std::size_t offset = 0; offset < x.size(); offset += limit)
        total.merge(square_block<T, Validate>(x.subspan(offset, std::min(limit, x.size() - offset)), peak));
    return total;
}

template<Real T>
struct DotRow : Shifted {
    using Shifted::Shifted;

    RADIX_KERNEL_INLINE void update(V a, V b) noexcept {
        if constexpr (std::same_as<T, float>) {
            high = madd(a, b, high);
            low = madd(absolute(a), absolute(b), low);
        } else {
            add(a, b);
        }
    }

    T finish(const T* row, VectorView<T> x, std::size_t end, Guard guard) const {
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

template<Real T>
void rows(MatrixView<T> a, VectorView<T> x, T* out, std::size_t begin, std::size_t end, double x_peak) {
    const auto count = x.size() / lanes * lanes;
    const auto stride = a.row_stride();
    auto i = begin;
#ifdef RADIX_SIMD_512
    if constexpr (std::same_as<T, float>) {
        // AVX-512 provides enough registers for eight independent rows
        // and their magnitude sums. Widen each x packet just once.
        for (; i + 8 <= end; i += 8) {
            const auto* p = a.row(i).data();
            DotRow<T> r0(0.), r1(0.), r2(0.), r3(0.), r4(0.), r5(0.), r6(0.), r7(0.);
            for (std::size_t k = 0; k < count; k += lanes) {
                const V y = unaligned(x.data()+k);
                r0.update(unaligned(p+k), y);
                r1.update(unaligned(p+stride+k), y);
                r2.update(unaligned(p+2*stride+k), y);
                r3.update(unaligned(p+3*stride+k), y);
                r4.update(unaligned(p+4*stride+k), y);
                r5.update(unaligned(p+5*stride+k), y);
                r6.update(unaligned(p+6*stride+k), y);
                r7.update(unaligned(p+7*stride+k), y);
            }
            out[i] = r0.finish(p, x, count, {});
            out[i+1] = r1.finish(p+stride, x, count, {});
            out[i+2] = r2.finish(p+2*stride, x, count, {});
            out[i+3] = r3.finish(p+3*stride, x, count, {});
            out[i+4] = r4.finish(p+4*stride, x, count, {});
            out[i+5] = r5.finish(p+5*stride, x, count, {});
            out[i+6] = r6.finish(p+6*stride, x, count, {});
            out[i+7] = r7.finish(p+7*stride, x, count, {});
        }
    }
    if constexpr (std::same_as<T, double>) {
        // Check a speculative bound while reading each row. If the
        // estimate fails, redo this group and subsequent groups with
        // the measured bound below. Never publish an unchecked result.
        auto guard = Guard::make<double>(16. * x_peak, count);
        guard.bound = guard.bias * (double(count) * double(count / lanes + 4) * 0x1p-106);
        for (; i + 4 <= end; i += 4) {
            const auto* p = a.row(i).data();
            DotRow<T> r0(guard.bias), r1(guard.bias), r2(guard.bias), r3(guard.bias);
            V p0 = splat(0.), p1 = p0, p2 = p0, p3 = p0;
            for (std::size_t k = 0; k < count; k += lanes) {
                const auto y = unaligned(x.data() + k);
                const auto update = [&](DotRow<T>& row, V& peak, const double* data) {
                    const V v = unaligned(data + k);
                    peak = greater(absolute(v), peak);
                    row.update(v, y);
                };
                update(r0, p0, p);
                update(r1, p1, p + stride);
                update(r2, p2, p + 2 * stride);
                update(r3, p3, p + 3 * stride);
            }
            const auto peak = peak_lane(greater(greater(p0, p1), greater(p2, p3)));
            if (!(peak >= 0x1p-8 && peak <= 16.)) break;
            out[i] = r0.finish(p, x, count, guard);
            out[i + 1] = r1.finish(p + stride, x, count, guard);
            out[i + 2] = r2.finish(p + 2 * stride, x, count, guard);
            out[i + 3] = r3.finish(p + 3 * stride, x, count, guard);
        }
    }
#endif
    for (; i + 4 <= end; i += 4) {
        const auto* p = a.row(i).data();
        Guard guard{};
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
            guard = Guard::make<double>(m * x_peak, count);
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

}  // namespace
}  // namespace radix::linalg::detail::simd
