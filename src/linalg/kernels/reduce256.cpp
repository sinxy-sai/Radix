#include "widened256.hpp"

namespace radix::linalg::detail::simd {
namespace {

enum class Operation { sum, dot, squares };

template <Operation Op, Real T> auto reduce(VectorView<T> x, VectorView<T> y, double factor) noexcept {
    constexpr bool square = Op == Operation::squares;
    using Result = std::conditional_t<square, double, T>;
    Accumulator<Result> result;
    Lanes first, second;
    auto tiny = _mm256_setzero_pd();
    const auto zero = _mm256_setzero_pd();
    const auto step = [&](Lanes& sums, std::size_t i) {
        const auto a = load(x.data() + i);
        if constexpr (square) {
            if constexpr (std::same_as<T, float>) {
                sums.product<false>(a, a);
            } else {
                const auto scaled = _mm256_mul_pd(a, _mm256_set1_pd(factor));
                sums.product<true>(scaled, scaled);
            }
        } else if constexpr (Op == Operation::sum) {
            sums.add<true>(a, zero);
        } else {
            const auto b = load(y.data() + i);
            const auto p = sums.product<NumericTraits<T>::needs_product_residual>(a, b);
            if constexpr (NumericTraits<T>::needs_product_residual) {
                const auto zeros =
                    _mm256_or_pd(_mm256_cmp_pd(a, zero, _CMP_EQ_OQ), _mm256_cmp_pd(b, zero, _CMP_EQ_OQ));
                const auto small = _mm256_cmp_pd(magnitude(p), _mm256_set1_pd(0x1p-969), _CMP_LT_OQ);
                tiny = _mm256_or_pd(tiny, _mm256_andnot_pd(zeros, small));
            }
        }
    };
    auto end = x.size() / 8 * 8;
    for (std::size_t i = 0; i < end; i += 8) {
        step(first, i);
        step(second, i + 4);
    }
    if (end + 4 <= x.size()) {
        step(first, end);
        end += 4;
    }
    if constexpr (Op == Operation::dot && NumericTraits<T>::needs_product_residual) {
        if (_mm256_movemask_pd(tiny)) {
            // A product residual may have fallen off the subnormal grid.
            for (std::size_t i = 0; i < x.size(); ++i) result.product(x[i], y[i]);
            return result;
        }
    }
    if (end >= 8) first.fold(second);
    first.fold(first.permuted<0x4e>());
    first.fold(first.permuted<0xb1>());
    result = Accumulator<Result>::bounded(low(first.hi), low(first.lo),
                                          low(first.peak) * (double(end + 7) * 0x1p-50));
    for (auto i = end; i < x.size(); ++i) {
        if constexpr (square) {
            const double t = x[i] * factor;
            result.product(t, t);
        } else if constexpr (Op == Operation::sum)
            result.add(x[i]);
        else
            result.product(x[i], y[i]);
    }
    return result;
}

} // namespace

// Before falling back to scalar compensation, recompute ambiguous
// binary32 dot products with a vector of two-word accumulators.
float refine_dot(VectorView<float> a, VectorView<float> b) {
    const auto total = reduce<Operation::dot>(a, b, 1.);
    return total.finish(a.size(), [&](std::size_t i) { return std::pair{a[i], b[i]}; });
}

RADIX_COLD static double replay_dot(VectorView<double> a, VectorView<double> b) {
    return numeric::products<double>(a.size(), [&](std::size_t i) { return std::pair{a[i], b[i]}; });
}

// Up to eight products. TwoSum recovers every high-word rounding error.
// A path through the low words has at most six additions. Their mass is
// below 8*u*sum(abs(products)) for u = 2^-53. Allow 256*u^2 and an absolute
// floor for underflow of products and residuals.
double short_dot(VectorView<double> a, VectorView<double> b) {
    const auto load_packet = [&](const double* data, std::size_t size) {
        if (size >= 4) return _mm256_loadu_pd(data);
        auto mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(size), _mm256_set_epi64x(3, 2, 1, 0));
        return _mm256_maskload_pd(data, mask);
    };
    const auto x = load_packet(a.data(), a.size()), y = load_packet(b.data(), a.size());
    const auto p = _mm256_mul_pd(x, y);
    Lanes terms{p, _mm256_fmsub_pd(x, y, p)};
    auto mass = magnitude(p);
    if (a.size() > 4) {
        const auto u = load_packet(a.data() + 4, a.size() - 4), v = load_packet(b.data() + 4, b.size() - 4);
        mass = _mm256_add_pd(mass, magnitude(terms.product<true, false>(u, v)));
    }
    const auto fold = [&](Lanes other) { terms.add<false>(other.hi, other.lo); };
    fold(terms.permuted<0x4e>());
    fold(terms.permuted<0xb1>());
    const auto radius = std::max(0x1p-900, horizontal(mass)) * 0x1p-98;
    const auto total = Accumulator<double>::bounded(low(terms.hi), low(terms.lo), radius);
    if (auto value = total.certified(a.size())) return *value;
    return replay_dot(a, b);
}

// A second SIMD pass is cheaper than scalar compensation after cancellation.
// For a block of 4096 values, choose B such that max |x| <= B*2^-11.
// Round each term to the nearest multiple of B*2^-52. Its coefficient
// and that of the residual on the B*2^-94 grid are at most 2^41.
// Verify the finer grid before accepting the two exact horizontal sums.
template <Real T> std::optional<Accumulator<T>> grid_sum(VectorView<T> x) noexcept {
    Accumulator<T> result;
    const double peak = maximum(x);
    if (peak == 0.) return result;
    if (!(peak > 0. && peak <= 0x1p988)) return std::nullopt;
    const int e = std::max(std::ilogb(peak) + 12, -920);
    const auto coarse = _mm256_set1_pd(std::scalbn(1.5, e));
    const auto fine = _mm256_set1_pd(std::scalbn(1.5, e - 42));
    constexpr std::size_t step = 4096;
    const auto end = x.size() / 4 * 4;
    for (std::size_t start = 0; start < end; start += step) {
        const auto limit = std::min(start + step, end);
        auto high = _mm256_setzero_pd(), low = high, mismatch = high;
        for (auto i = start; i < limit; i += 4) {
            const auto v = load(x.data() + i);
            const auto h = _mm256_sub_pd(_mm256_add_pd(coarse, v), coarse);
            const auto l = _mm256_sub_pd(v, h);
            const auto q = _mm256_sub_pd(_mm256_add_pd(fine, l), fine);
            mismatch = _mm256_or_pd(mismatch, _mm256_cmp_pd(q, l, _CMP_NEQ_UQ));
            high = _mm256_add_pd(high, h);
            low = _mm256_add_pd(low, l);
        }
        if (_mm256_movemask_pd(mismatch)) return std::nullopt;
        result.merge(Accumulator<T>::bounded(horizontal(high), horizontal(low), 0.));
    }
    for (auto i = end; i < x.size(); ++i) result.add(x[i]);
    return result;
}
template std::optional<Accumulator<float>> grid_sum(VectorView<float>) noexcept;
template std::optional<Accumulator<double>> grid_sum(VectorView<double>) noexcept;

template <VectorOp Op> float direct256(VectorView<float> a, VectorView<float> b) {
    return direct<Op == VectorOp::dot, Op == VectorOp::mean>(a, b);
}

template float direct256<VectorOp::sum>(VectorView<float>, VectorView<float>);
template float direct256<VectorOp::mean>(VectorView<float>, VectorView<float>);
template float direct256<VectorOp::dot>(VectorView<float>, VectorView<float>);

template <Real T> Accumulator<T> sum(VectorView<T> x) noexcept {
    if constexpr (std::same_as<T, float>)
        return float_blocks<false>(x, {});
    else
        return reduce<Operation::sum, T>(x, {}, 1);
}

template <Real T> Accumulator<T> dot(VectorView<T> x, VectorView<T> y) noexcept {
    if constexpr (std::same_as<T, float>)
        return float_blocks<true>(x, y);
    else
        return reduce<Operation::dot, T>(x, y, 1);
}

template <Real T> Accumulator<double> squares(VectorView<T> x, double factor) noexcept {
    return reduce<Operation::squares, T>(x, {}, factor);
}

template <Real T> double maximum(VectorView<T> x) noexcept {
    auto largest = _mm256_setzero_pd(), nan = largest;
    std::size_t i = 0;
    if (x.size() >= 64) {
        auto m1 = largest, m2 = largest, m3 = largest;
        for (; i + 16 <= x.size(); i += 16) {
            const auto a = magnitude(load(x.data() + i));
            const auto b = magnitude(load(x.data() + i + 4));
            const auto c = magnitude(load(x.data() + i + 8));
            const auto d = magnitude(load(x.data() + i + 12));
            const auto ab = _mm256_cmp_pd(a, b, _CMP_UNORD_Q);
            const auto cd = _mm256_cmp_pd(c, d, _CMP_UNORD_Q);
            nan = _mm256_or_pd(nan, _mm256_or_pd(ab, cd));
            largest = _mm256_max_pd(largest, a);
            m1 = _mm256_max_pd(m1, b);
            m2 = _mm256_max_pd(m2, c);
            m3 = _mm256_max_pd(m3, d);
        }
        largest = _mm256_max_pd(_mm256_max_pd(largest, m1), _mm256_max_pd(m2, m3));
    }
    for (; i + 4 <= x.size(); i += 4) {
        const auto a = magnitude(load(x.data() + i));
        nan = _mm256_or_pd(nan, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
        largest = _mm256_max_pd(largest, a);
    }
    if (_mm256_movemask_pd(nan)) return std::numeric_limits<double>::quiet_NaN();
    alignas(32) double h[4];
    _mm256_store_pd(h, largest);
    double answer = *std::max_element(h, h + 4);
    for (; i < x.size(); ++i) {
        if (!radix::detail::is_finite(x[i])) return x[i];
        answer = std::max(answer, std::abs(double(x[i])));
    }
    return answer;
}

#define RADIX_INSTANTIATE(T)                                                                                 \
    template Accumulator<T> sum(VectorView<T>) noexcept;                                                     \
    template Accumulator<T> dot(VectorView<T>, VectorView<T>) noexcept;                                      \
    template double maximum(VectorView<T>) noexcept;                                                         \
    template Accumulator<double> squares(VectorView<T>, double) noexcept
RADIX_INSTANTIATE(float);
RADIX_INSTANTIATE(double);
#undef RADIX_INSTANTIATE

} // namespace radix::linalg::detail::simd
