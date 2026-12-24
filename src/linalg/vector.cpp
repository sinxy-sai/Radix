#include <radix/linalg.hpp>
#include <radix/core/constants.hpp>
#include <radix/elementary.hpp>
#include "reduction.hpp"

#include <algorithm>
#include <cmath>

namespace radix::linalg {

template<Real T>
T sum(VectorView<T> x) {
    detail::Accumulator<T> result;
    for (T v : x) result.add(v);
    return result.finish(x.size(), [&](std::size_t i) { return std::pair{x[i], T{1}}; });
}

template<Real T>
T dot(VectorView<T> a, VectorView<T> b) {
    if (a.size() != b.size()) throw ShapeError("dot requires equal vector lengths");
    return detail::products<T>(a.size(), [&](std::size_t i) { return std::pair{a[i], b[i]}; });
}

template<Real T>
T norm(VectorView<T> x) noexcept {
    T largest{};
    bool nan = false;
    for (T v : x) {
        if (std::isinf(v)) return constants::infinity<T>;
        nan |= std::isnan(v);
        largest = std::max(largest, std::abs(v));
    }
    if (nan) return constants::quiet_nan<T>;
    if (largest == 0) return T{0};

    // Scale by a power of two so squaring the largest entry is safe.
    // Keep the square root and the inverse scaling in binary64 for float.
    const int exponent = std::ilogb(largest);
    detail::Accumulator<double> squares;
    for (T v : x) {
        const double t = std::scalbn(static_cast<double>(v), -exponent);
        squares.product(t, t);
    }
    return static_cast<T>(std::scalbn(elementary::sqrt(squares.approximate()), exponent));
}

template float sum(VectorView<float>);
template double sum(VectorView<double>);
template float norm(VectorView<float>) noexcept;
template double norm(VectorView<double>) noexcept;
template float dot(VectorView<float>, VectorView<float>);
template double dot(VectorView<double>, VectorView<double>);

}  // namespace radix::linalg
