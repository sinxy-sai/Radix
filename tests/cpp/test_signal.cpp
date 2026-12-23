#include <radix/signal.hpp>
#include "check.hpp"

template<radix::Real T>
void run() {
    namespace sig = radix::signal;
    const T x[] = {2, 5, 1, -99, 4, 3, 2};
    const T kernel[] = {-1, 0, 1};
    const auto edges = sig::correlate2d<T>({x, 2, 3, 4}, {kernel, 1, 3});
    check(edges(0, 0) == 3 && edges(0, 1) == -1 && edges(1, 2) == -1, "correlation");
    const radix::Complex<T> input[] = {1, 2, 3, 4};
    const radix::Complex<T> expected[] = {10, {-2, 2}, -2, {-2, -2}};
    const auto spectrum = sig::fft<T>(input);
    const auto recovered = sig::ifft<T>(spectrum);
    check(radix::memory::is_aligned(spectrum.data()) && radix::memory::is_aligned(edges.data()),
          "aligned signal outputs");
    for (std::size_t i = 0; i < 4; ++i) {
        check(spectrum[i] == expected[i], "FFT signs");
        check(recovered[i] == input[i], "FFT normalization");
    }
    expect_error<radix::ShapeError>([] { (void)sig::fft<T>({}); }, "empty FFT");
}

int main() {
    run<float>();
    run<double>();
}
