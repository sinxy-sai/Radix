#include <radix/math.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

void check(bool ok, const char* name) {
    // Keep checks enabled in Release builds.
    if (!ok) throw std::runtime_error(name);
}

void test_sqrt() {
    using Limits = std::numeric_limits<double>;
    check(std::signbit(radix::sqrt(-0.0)), "sqrt(-0)");
    check(std::isnan(radix::sqrt(-1.0)), "sqrt(-1)");
    check(std::isnan(radix::sqrt(Limits::quiet_NaN())), "sqrt(NaN)");
    for (double x : {0.0, 1.0, 2.0, 4.0, Limits::denorm_min(), Limits::min(),
                     Limits::max(), Limits::infinity()}) {
        check(radix::sqrt(x) == std::sqrt(x), "sqrt at boundary");
    }
    std::mt19937_64 rng(2026);
    for (int i = 0; i < 50000; ++i) {
        const std::uint64_t bits = rng() & 0x7fffffffffffffffULL;
        const double x = std::bit_cast<double>(bits);
        if (std::isfinite(x)) check(radix::sqrt(x) == std::sqrt(x), "sqrt bit mismatch");
    }
}

void test_linalg() {
    const double x[] = {1e16, 1, -1e16};
    const double ones[] = {1, 1, 1};
    check(radix::sum(x) == 1, "compensated sum");
    check(radix::dot(x, ones) == 1, "compensated dot");
    check(radix::norm(std::array{3.0, 4.0}) == 5.0, "norm");
    check(radix::norm({}) == 0.0, "empty norm");

    const double a[] = {1, 2, 3, 4, 5, 6};
    const double b[] = {1, 2, 3};
    auto product = radix::matmul({a, 2, 3}, {b, 3, 1});
    check(product.rows() == 2 && product.cols() == 1, "matrix dimensions");
    check(product(0, 0) == 14 && product(1, 0) == 32, "matrix product");
    const auto smooth = radix::correlate2d(product.view(), {ones, 3, 1});
    check(smooth(0, 0) == 60 && smooth(1, 0) == 78, "edge handling");
    bool bad_shape = false, overflow = false;
    try { radix::MatrixView view(a, 2, 4); }
    catch (const std::invalid_argument&) { bad_shape = true; }
    try { radix::MatrixView view({}, std::numeric_limits<std::size_t>::max(), 2); }
    catch (const std::length_error&) { overflow = true; }
    check(bad_shape && overflow, "invalid matrix views");
}

void test_fft() {
    const radix::Complex signal[] = {1, 2, 3, 4};
    const radix::Complex expected[] = {10, {-2, 2}, -2, {-2, -2}};
    const auto spectrum = radix::fft(signal);
    const auto recovered = radix::ifft(spectrum);
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::abs(spectrum[i] - expected[i]) < 1e-12, "FFT");
        check(std::abs(recovered[i] - signal[i]) < 1e-12, "inverse FFT");
    }
}

}  // namespace

int main() {
    try {
        test_sqrt();
        test_linalg();
        test_fft();
        std::cout << "Radix native checks passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
