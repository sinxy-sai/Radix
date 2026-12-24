#include "dispatch.hpp"

#include <algorithm>
#include <immintrin.h>

namespace radix::linalg::detail::simd {
namespace {

RADIX_KERNEL_INLINE __m256d load(const double* p) noexcept { return _mm256_loadu_pd(p); }
RADIX_KERNEL_INLINE __m256d load(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}
RADIX_KERNEL_INLINE __m256d magnitude(__m256d v) noexcept {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.), v);
}

// Four independent compensated binary64 reductions. With a zero initial low
// part, |RN(r + product_error)| <= 3 * peak by differencing consecutive lows.
// The two rounding errors per update therefore sum to less than 8*u*peak,
// u = 2^-53. Subnormal additions of binary64 operands are exact.
struct Lanes {
    __m256d hi{}, lo{}, peak{};

    template<bool Bound>
    RADIX_KERNEL_INLINE void add(__m256d value, __m256d error) noexcept {
        const auto next = _mm256_add_pd(hi, value);
        const auto z = _mm256_sub_pd(next, hi);
        const auto residual = _mm256_add_pd(
            _mm256_sub_pd(hi, _mm256_sub_pd(next, z)), _mm256_sub_pd(value, z));
        hi = next;
        lo = _mm256_add_pd(lo, _mm256_add_pd(residual, error));
        if constexpr (Bound) peak = _mm256_max_pd(peak, magnitude(lo));
    }

    template<bool Residual, bool Bound = true>
    RADIX_KERNEL_INLINE __m256d product(__m256d a, __m256d b) noexcept {
        const auto p = _mm256_mul_pd(a, b);
        if constexpr (Residual) add<Bound>(p, _mm256_fmsub_pd(a, b, p));
        else add<Bound>(p, _mm256_setzero_pd());
        return p;
    }

    RADIX_KERNEL_INLINE void accumulate(__m256d x, __m256d y) noexcept {
        product<true>(x, y);
    }

    // Each of the three horizontal stages combines the two high parts
    // with TwoSum, then accumulates their residual and both low parts.
    RADIX_KERNEL_INLINE void fold(Lanes other) noexcept {
        peak = _mm256_max_pd(peak, other.peak);
        add<true>(other.hi, other.lo);
    }

    template<int Permute>
    RADIX_KERNEL_INLINE Lanes permuted() const noexcept {
        return {_mm256_permute4x64_pd(hi, Permute), _mm256_permute4x64_pd(lo, Permute),
                _mm256_permute4x64_pd(peak, Permute)};
    }

    template<class Fn>
    void unpack(std::size_t n, std::size_t width, const Fn& fn) const {
        alignas(32) double h[4], l[4], e[4];
        _mm256_store_pd(h, hi);
        _mm256_store_pd(l, lo);
        _mm256_store_pd(e, _mm256_mul_pd(peak, _mm256_set1_pd(double(n) * 0x1p-50)));
        for (std::size_t j = 0; j < width; ++j) fn(j, h[j], l[j], e[j]);
    }
};

RADIX_KERNEL_INLINE double low(__m256d v) noexcept {
    return _mm_cvtsd_f64(_mm256_castpd256_pd128(v));
}

RADIX_KERNEL_INLINE double horizontal(__m256d v) noexcept {
    auto h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}

// Every binary32 product is exact in binary64. Track the sum of magnitudes
// alongside the sum. At fewer than 2^50 steps, 4*n*u times the computed
// magnitude sum bounds the absolute error, including its own rounding.
struct FloatProducts {
    __m256d hi{}, absolute{};

    RADIX_KERNEL_INLINE void accumulate(__m256d a, __m256d b) noexcept {
        hi = _mm256_fmadd_pd(a, b, hi);
        absolute = _mm256_fmadd_pd(magnitude(a), magnitude(b), absolute);
    }

    template<class Fn>
    void unpack(std::size_t n, std::size_t width, const Fn& fn) const {
        alignas(32) double h[4], e[4];
        _mm256_store_pd(h, hi);
        _mm256_store_pd(e, _mm256_mul_pd(absolute, _mm256_set1_pd(double(n) * 0x1p-51)));
        for (std::size_t j = 0; j < width; ++j) fn(j, h[j], 0., e[j]);
    }
};

template<bool Dot>
Accumulator<float> float_vector(VectorView<float> a, VectorView<float> b) noexcept {
    FloatProducts s[4]{};
    auto end = a.size() / 16 * 16;
    for (std::size_t i = 0; i < end; i += 16) {
        for (std::size_t j = 0; j < 4; ++j) {
            const auto offset = i + 4 * j;
            s[j].accumulate(load(a.data() + offset),
                            Dot ? load(b.data() + offset) : _mm256_set1_pd(1.));
        }
    }
    for (; end + 4 <= a.size(); end += 4)
        s[0].accumulate(load(a.data() + end), Dot ? load(b.data() + end) : _mm256_set1_pd(1.));
    const auto h = _mm256_add_pd(_mm256_add_pd(s[0].hi, s[1].hi), _mm256_add_pd(s[2].hi, s[3].hi));
    const auto scale = _mm256_add_pd(_mm256_add_pd(s[0].absolute, s[1].absolute),
                                     _mm256_add_pd(s[2].absolute, s[3].absolute));
    auto result = Accumulator<float>::bounded(horizontal(h), 0.,
                     horizontal(scale) * (double(end / 16 + 7) * 0x1p-51));
    for (auto i = end; i < a.size(); ++i) {
        if constexpr (Dot) result.product(a[i], b[i]);
        else result.add(a[i]);
    }
    return result;
}

template<bool Dot>
Accumulator<float> float_blocks(VectorView<float> a, VectorView<float> b) noexcept {
    // Bound the length of each serial sum. Compensation between blocks
    // keeps the uncertainty narrow even when the input has millions of terms.
    constexpr std::size_t block = 1024;
    if (a.size() <= block) return float_vector<Dot>(a, b);
    Accumulator<float> result;
    for (std::size_t first = 0; first < a.size(); first += block) {
        const auto n = std::min(block, a.size() - first);
        const auto y = Dot ? b.subspan(first, n) : VectorView<float>{};
        result.merge(float_vector<Dot>(a.subspan(first, n), y));
    }
    return result;
}

enum class Operation { sum, dot, squares };

template<Operation Op, Real T>
auto reduce(VectorView<T> x, VectorView<T> y, double factor) noexcept {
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
                sums.product<false, false>(a, a);
            } else {
                const auto scaled = _mm256_mul_pd(a, _mm256_set1_pd(factor));
                sums.product<true, false>(scaled, scaled);
            }
        } else if constexpr (Op == Operation::sum) {
            sums.add<true>(a, zero);
        } else {
            const auto b = load(y.data() + i);
            const auto p = sums.product<NumericTraits<T>::needs_product_residual>(a, b);
            if constexpr (NumericTraits<T>::needs_product_residual) {
                const auto zeros = _mm256_or_pd(_mm256_cmp_pd(a, zero, _CMP_EQ_OQ),
                                                 _mm256_cmp_pd(b, zero, _CMP_EQ_OQ));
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
        } else if constexpr (Op == Operation::sum) result.add(x[i]);
        else result.product(x[i], y[i]);
    }
    return result;
}

constexpr std::size_t depth = 128;
constexpr std::size_t groups = cols_per_tile / 4;
using Panel = __m256d[groups][depth];
template<Real T>
using MatrixLanes = std::conditional_t<std::same_as<T, float>, FloatProducts, Lanes>;

// Pack a panel of B in the order used by the register kernel. Padding is
// local to the panel, never read past a user row or written past its end.
template<Real T>
bool pack(MatrixView<T> b, std::size_t k, std::size_t col, std::size_t n,
          std::size_t width, Panel& panel) noexcept {
    auto unsafe = _mm256_setzero_pd();
    for (std::size_t t = 0; t < n; ++t) {
        const T* row = b.row(k + t).data() + col;
        for (std::size_t j = 0; j < width; j += 4) {
            __m256d v;
            if (j + 4 <= width) v = load(row + j);
            else {
                alignas(32) double tail[4]{};
                for (std::size_t l = 0; l < width - j; ++l) tail[l] = row[j + l];
                v = _mm256_load_pd(tail);
            }
            if constexpr (std::same_as<T, double>) {
                const auto small = _mm256_cmp_pd(magnitude(v), _mm256_set1_pd(0x1p-480), _CMP_LT_OQ);
                const auto zeros = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_EQ_OQ);
                unsafe = _mm256_or_pd(unsafe, _mm256_andnot_pd(zeros, small));
            }
            panel[j / 4][t] = v;
        }
    }
    return _mm256_movemask_pd(unsafe) == 0;
}

template<Real T>
bool update(const T* a, MatrixLanes<T>* sums, const Panel& panel, std::size_t n,
            std::size_t vectors) noexcept {
    // Normal products of nonzero operands >= 2^-480 have representable
    // residuals. Route smaller operands through the scalar product guard.
    if constexpr (std::same_as<T, double>) {
        for (std::size_t t = 0; t < n; ++t)
            if (a[t] != 0 && std::abs(a[t]) < 0x1p-480) return false;
    }
    std::size_t j = 0;
    for (; j + 1 < vectors; j += 2) {
        auto left = sums[j], right = sums[j + 1];
        for (std::size_t t = 0; t < n; ++t) {
            const auto x = _mm256_set1_pd(a[t]);
            left.accumulate(x, panel[j][t]);
            right.accumulate(x, panel[j + 1][t]);
        }
        sums[j] = left;
        sums[j + 1] = right;
    }
    if (j < vectors) {
        auto single = sums[j];
        for (std::size_t t = 0; t < n; ++t)
            single.accumulate(_mm256_set1_pd(a[t]), panel[j][t]);
        sums[j] = single;
    }
    return true;
}

}  // namespace

template<Real T>
Accumulator<T> sum(VectorView<T> x) noexcept {
    if constexpr (std::same_as<T, float>) return float_blocks<false>(x, {});
    else return reduce<Operation::sum, T>(x, {}, 1);
}

template<Real T>
Accumulator<T> dot(VectorView<T> x, VectorView<T> y) noexcept {
    if constexpr (std::same_as<T, float>) return float_blocks<true>(x, y);
    else return reduce<Operation::dot, T>(x, y, 1);
}

template<Real T>
Accumulator<double> squares(VectorView<T> x, double factor) noexcept {
    return reduce<Operation::squares, T>(x, {}, factor);
}

template<Real T>
double maximum(VectorView<T> x) noexcept {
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
        if (!std::isfinite(x[i])) return x[i];
        answer = std::max(answer, std::abs(double(x[i])));
    }
    return answer;
}

template<Real T>
bool tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result, std::size_t row,
          std::size_t col, std::size_t rows, std::size_t cols) {
    Panel panel;
    MatrixLanes<T> sums[rows_per_tile][groups]{};
    for (std::size_t k = 0; k < a.cols(); k += depth) {
        const auto n = std::min(depth, a.cols() - k);
        if (!pack(b, k, col, n, cols, panel)) return false;
        for (std::size_t i = 0; i < rows; ++i)
            if (!update(a.row(row + i).data() + k, sums[i], panel, n, (cols + 3) / 4)) return false;
    }
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; j += 4) {
            const auto width = std::min<std::size_t>(4, cols - j);
            sums[i][j / 4].unpack(a.cols(), width, [&](std::size_t l, double h, double lo, double e) {
                const auto cell = Accumulator<T>::bounded(h, lo, e);
                const auto c = col + j + l;
                result(row + i, c) = cell.finish(a.cols(), [&](std::size_t k) {
                    return std::pair{a(row + i, k), b(k, c)};
                });
            });
        }
    }
    return true;
}

#define RADIX_INSTANTIATE(T) \
    template Accumulator<T> sum(VectorView<T>) noexcept; \
    template Accumulator<T> dot(VectorView<T>, VectorView<T>) noexcept; \
    template double maximum(VectorView<T>) noexcept; \
    template Accumulator<double> squares(VectorView<T>, double) noexcept; \
    template bool tile(MatrixView<T>, MatrixView<T>, Matrix<T>&, std::size_t, \
                       std::size_t, std::size_t, std::size_t)
RADIX_INSTANTIATE(float);
RADIX_INSTANTIATE(double);
#undef RADIX_INSTANTIATE

}  // namespace radix::linalg::detail::simd
