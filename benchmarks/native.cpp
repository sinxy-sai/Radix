#include <radix/radix.hpp>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
volatile double sink;

template<class Function>
double time_batch(Function& fn, int count) {
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) sink = static_cast<double>(fn());
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

template<radix::Real T, class Function>
void measure(std::string_view op, std::size_t n, Function fn, bool quick) {
    const int repeats = quick ? 3 : 9;
    const double target_ns = quick ? 1e6 : 8e6;
    int count = 1;
    time_batch(fn, 3);
    while (time_batch(fn, count) < target_ns && count < (1 << 22)) count *= 2;
    std::vector<double> samples(repeats);
    for (auto& t : samples) t = time_batch(fn, count) / count;
    std::sort(samples.begin(), samples.end());
    std::cout << RADIX_VERSION << ',' << RADIX_BUILD_ID << ',' << op << ',' << sizeof(T) * 8
              << ',' << n << ',' << count << ',' << repeats << ',' << samples.front()
              << ',' << samples[repeats / 2] << '\n';
}

template<radix::Real T>
void run(bool quick) {
    using namespace radix;
    constexpr std::size_t n = 4096, side = 64;
    std::vector<T> a(n), b(n);
    std::vector<Complex<T>> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>((i * 37) % 257 + 1) / T{127};
        b[i] = static_cast<T>(static_cast<int>((i * 79) % 251) - 125) / T{121};
        z[i] = {a[i], b[i]};
    }
    const MatrixView<T> image(a, side, side), right(b, side, side);
    const MatrixView<T> kernel({b.data(), 9}, 3, 3);
    measure<T>("zeros", n, [=] { return Buffer<T>(n)[0]; }, quick);
    measure<T>("sqrt", 1, [&] { return elementary::sqrt(a[0]); }, quick);
    measure<T>("sqrt_array", n, [&] { return elementary::sqrt<T>(a)[0]; }, quick);
    measure<T>("sum", n, [&] { return linalg::sum<T>(a); }, quick);
    measure<T>("dot", n, [&] { return linalg::dot<T>(a, b); }, quick);
    measure<T>("norm", n, [&] { return linalg::norm<T>(a); }, quick);
    measure<T>("matmul", side, [&] { return linalg::matmul(image, right)(0, 0); }, quick);
    measure<T>("correlate2d", side, [&] { return signal::correlate2d(image, kernel)(0, 0); }, quick);
    measure<T>("fft", n, [&] { return signal::fft<T>(z)[1].real(); }, quick);
    measure<T>("ifft", n, [&] { return signal::ifft<T>(z)[1].real(); }, quick);
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "Usage: radix_bench [--quick]\n";
        return 2;
    }
    std::cout << std::setprecision(12)
              << "version,compiler,op,bits,n,iterations,repeats,min_ns,median_ns\n";
    run<float>(quick);
    run<double>(quick);
}
