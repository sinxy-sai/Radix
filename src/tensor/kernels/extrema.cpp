#include "extrema.hpp"

#include <cmath>
#include <immintrin.h>

namespace radix::tensor::avx2 {
namespace {

template<Real T, bool Maximum>
T scan(VectorView<T> row) noexcept {
    constexpr std::size_t lanes = 32 / sizeof(T);
    auto load = [](const T* p) {
        if constexpr (std::same_as<T, float>) return _mm256_loadu_ps(p);
        else return _mm256_loadu_pd(p);
    };
    auto merge = [](auto a, auto b) {
        if constexpr (std::same_as<T, float>) return Maximum ? _mm256_max_ps(a, b) : _mm256_min_ps(a, b);
        else return Maximum ? _mm256_max_pd(a, b) : _mm256_min_pd(a, b);
    };
    auto nan = [](auto v) {
        if constexpr (std::same_as<T, float>) return _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        else return _mm256_castpd_si256(_mm256_cmp_pd(v, v, _CMP_UNORD_Q));
    };
    auto better = [](T a, T b) { return Maximum ? a >= b : a <= b; };

    // The caller supplies at least four vectors. Track unordered lanes
    // independently: MIN/MAX may replace a NaN with the second operand.
    auto a = load(row.data()), b = a, c = a, d = a;
    auto mask = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 4*lanes <= row.size(); i += 4*lanes) {
        const T* p = row.data() + i;
        const auto x = load(p), y = load(p+lanes), z = load(p+2*lanes), w = load(p+3*lanes);
        a = merge(a, x);
        b = merge(b, y);
        c = merge(c, z);
        d = merge(d, w);
        const auto m = _mm256_or_si256(_mm256_or_si256(nan(x), nan(y)), _mm256_or_si256(nan(z), nan(w)));
        mask = _mm256_or_si256(mask, m);
    }
    if (!_mm256_testz_si256(mask, mask)) return std::numeric_limits<T>::quiet_NaN();
    alignas(32) T values[lanes];
    const auto v = merge(merge(a,b), merge(c,d));
    if constexpr (std::same_as<T, float>) _mm256_store_ps(values,v);
    else _mm256_store_pd(values,v);
    T result = values[0];
    for (T x : values) if (better(x,result)) result = x;
    for (; i < row.size(); ++i) {
        if (std::isnan(row[i])) return row[i];
        if (better(row[i],result)) result = row[i];
    }
    // Equal zeros are distinguishable. Match the scalar tie rule.
    if (result == 0)
        for (std::size_t j = row.size(); j-- > 0;) if (row[j] == 0) return row[j];
    return result;
}

}  // namespace

template<Real T>
T extreme(VectorView<T> row, bool maximum) noexcept {
    return maximum ? scan<T,true>(row) : scan<T,false>(row);
}

template float extreme(VectorView<float>, bool) noexcept;
template double extreme(VectorView<double>, bool) noexcept;

}  // namespace radix::tensor::avx2
