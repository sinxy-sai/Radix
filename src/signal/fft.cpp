#include <radix/signal.hpp>

#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace radix::signal {
namespace {

template<Real T>
std::vector<Complex<T>> transform(std::span<const Complex<T>> input, bool inverse) {
    const auto n = input.size();
    if (!std::has_single_bit(n))
        throw std::invalid_argument("FFT length must be a positive power of two");
    std::vector<Complex<T>> data(input.begin(), input.end());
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

    std::vector<Complex<T>> roots(n / 2);
    const double step = (inverse ? 2.0 : -2.0) * std::numbers::pi / static_cast<double>(n);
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
std::vector<Complex<T>> fft(std::span<const Complex<T>> x) { return transform(x, false); }
template<Real T>
std::vector<Complex<T>> ifft(std::span<const Complex<T>> x) { return transform(x, true); }

template std::vector<Complex<float>> fft(std::span<const Complex<float>>);
template std::vector<Complex<double>> fft(std::span<const Complex<double>>);
template std::vector<Complex<float>> ifft(std::span<const Complex<float>>);
template std::vector<Complex<double>> ifft(std::span<const Complex<double>>);

}  // namespace radix::signal
