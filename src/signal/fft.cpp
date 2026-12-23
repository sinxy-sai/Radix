#include <radix/signal.hpp>
#include <radix/core/constants.hpp>

#include <bit>
#include <cmath>
#include <utility>

namespace radix::signal {
namespace {

template<Real T>
Buffer<Complex<T>> transform(VectorView<Complex<T>> input, bool inverse) {
    const auto n = input.size();
    if (!std::has_single_bit(n))
        throw ShapeError("FFT length must be a positive power of two");
    Buffer<Complex<T>> data(input);
    if (n == 1) return data;

    // Bit-reversed order lets each stage combine adjacent subtransforms.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        auto bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }

    Buffer<Complex<T>> roots(n / 2);
    const double step = (inverse ? constants::tau<double> : -constants::tau<double>)
                        / static_cast<double>(n);
    for (std::size_t k = 0; k < n / 2; ++k) {
        const double angle = step * static_cast<double>(k);
        roots[k] = {static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle))};
    }
    if (n >= 4) roots[n / 4] = {T{0}, inverse ? T{1} : T{-1}};

    for (std::size_t half = 1; half < n; half *= 2) {
        const auto stride = n / (2 * half);
        for (std::size_t start = 0; start < n; start += 2 * half) {
            for (std::size_t j = 0; j < half; ++j) {
                const auto even = data[start + j];
                const auto odd = data[start + j + half] * roots[j * stride];
                data[start + j] = even + odd;
                data[start + j + half] = even - odd;
            }
        }
    }
    if (inverse)
        for (auto& v : data) v /= static_cast<T>(n);
    return data;
}

}  // namespace

template<Real T>
Buffer<Complex<T>> fft(VectorView<Complex<T>> x) { return transform(x, false); }
template<Real T>
Buffer<Complex<T>> ifft(VectorView<Complex<T>> x) { return transform(x, true); }

template Buffer<Complex<float>> fft(VectorView<Complex<float>>);
template Buffer<Complex<double>> fft(VectorView<Complex<double>>);
template Buffer<Complex<float>> ifft(VectorView<Complex<float>>);
template Buffer<Complex<double>> ifft(VectorView<Complex<double>>);

}  // namespace radix::signal
