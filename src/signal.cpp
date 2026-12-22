#include <radix/math.hpp>

#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace radix {
namespace {

std::vector<Complex> transform(std::span<const Complex> input, bool inverse) {
    const auto n = input.size();
    if (!std::has_single_bit(n))
        throw std::invalid_argument("FFT length must be a positive power of two");
    std::vector<Complex> data(input.begin(), input.end());
    if (n == 1) return data;

    // Bit-reverse the indices so each stage can combine adjacent subtransforms.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        auto bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }

    // Generate each root once, avoiding cumulative error from repeated rotation.
    std::vector<Complex> roots(n / 2);
    const double step = (inverse ? 2.0 : -2.0) * std::numbers::pi / static_cast<double>(n);
    for (std::size_t k = 0; k < n / 2; ++k) {
        const double angle = step * static_cast<double>(k);
        roots[k] = {std::cos(angle), std::sin(angle)};
    }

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
        for (auto& v : data) v /= static_cast<double>(n);
    return data;
}

}  // namespace

std::vector<Complex> fft(std::span<const Complex> x) { return transform(x, false); }
std::vector<Complex> ifft(std::span<const Complex> x) { return transform(x, true); }

}  // namespace radix
