#include <radix/linalg.hpp>
#include <radix/elementary.hpp>
#include "backend/scalar/reduction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace radix::linalg {

template<Real T>
T sum(VectorView<T> x) noexcept {
    backend::scalar::Accumulator<T> result;
    for (T v : x) result.add(v);
    return result.value();
}

template<Real T>
T dot(VectorView<T> a, VectorView<T> b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot requires equal lengths");
    backend::scalar::Accumulator<T> result;
    for (std::size_t i = 0; i < a.size(); ++i) result.add_product(a[i], b[i]);
    return result.value();
}

template<Real T>
T norm(VectorView<T> x) noexcept {
    // Scaling avoids overflow and underflow during squaring. Infinity wins over NaN.
    T scale{};
    bool has_nan = false;
    for (T v : x) {
        if (std::isinf(v)) return std::numeric_limits<T>::infinity();
        has_nan |= std::isnan(v);
        scale = std::max(scale, std::abs(v));
    }
    if (has_nan) return std::numeric_limits<T>::quiet_NaN();
    if (scale == 0) return T{0};
    backend::scalar::Accumulator<T> squares;
    for (T v : x) {
        const T scaled = v / scale;
        squares.add_product(scaled, scaled);
    }
    return scale * elementary::sqrt(squares.value());
}

template float sum(VectorView<float>) noexcept;
template double sum(VectorView<double>) noexcept;
template float norm(VectorView<float>) noexcept;
template double norm(VectorView<double>) noexcept;
template float dot(VectorView<float>, VectorView<float>);
template double dot(VectorView<double>, VectorView<double>);

}  // namespace radix::linalg
