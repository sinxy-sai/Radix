#include <radix/radix.hpp>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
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
    constexpr std::size_t n = 4096;
    Buffer<T> a(n), b(n), wide(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>((i * 37) % 257 + 1) / T{257};
        b[i] = (static_cast<T>((i * 79) % 251) - T{125.5}) / T{64};
        wide[i] = b[i] * T{4};
    }
    const auto unary = [&](const std::string& name, T (*scalar)(T),
                           Buffer<T> (*batch)(VectorView<T>), VectorView<T> x) {
        measure<T>(name, 1, [&] { return scalar(x[0]); }, quick);
        measure<T>(name + "_array", n, [&] { return batch(x)[0]; }, quick);
    };
    const auto binary = [&](const std::string& name, T (*scalar)(T, T),
                            Buffer<T> (*batch)(VectorView<T>, VectorView<T>),
                            VectorView<T> x, VectorView<T> y) {
        measure<T>(name, 1, [&] { return scalar(x[0], y[0]); }, quick);
        measure<T>(name + "_array", n, [&] { return batch(x, y)[0]; }, quick);
    };
    measure<T>("zeros", n, [=] { return Buffer<T>(n)[0]; }, quick);
    unary("abs", arithmetic::abs<T>, arithmetic::abs<T>, wide);
    unary("trunc", arithmetic::trunc<T>, arithmetic::trunc<T>, wide);
    unary("floor", arithmetic::floor<T>, arithmetic::floor<T>, wide);
    unary("ceil", arithmetic::ceil<T>, arithmetic::ceil<T>, wide);
    unary("round", arithmetic::round<T>, arithmetic::round<T>, wide);
    binary("add", arithmetic::add<T>, arithmetic::add<T>, wide, b);
    binary("subtract", arithmetic::subtract<T>, arithmetic::subtract<T>, wide, b);
    binary("multiply", arithmetic::multiply<T>, arithmetic::multiply<T>, wide, b);
    binary("divide", arithmetic::divide<T>, arithmetic::divide<T>, wide, b);
    binary("fmod", arithmetic::fmod<T>, arithmetic::fmod<T>, wide, b);
    unary("sqrt", elementary::sqrt<T>, elementary::sqrt<T>, a);
    unary("exp", elementary::exp<T>, elementary::exp<T>, wide);
    unary("expm1", elementary::expm1<T>, elementary::expm1<T>, wide);
    unary("exp2", elementary::exp2<T>, elementary::exp2<T>, wide);
    unary("log", elementary::log<T>, elementary::log<T>, a);
    unary("log1p", elementary::log1p<T>, elementary::log1p<T>, a);
    unary("log2", elementary::log2<T>, elementary::log2<T>, a);
    unary("log10", elementary::log10<T>, elementary::log10<T>, a);
    unary("sin", elementary::sin<T>, elementary::sin<T>, wide);
    unary("cos", elementary::cos<T>, elementary::cos<T>, wide);
    unary("tan", elementary::tan<T>, elementary::tan<T>, wide);
    unary("asin", elementary::asin<T>, elementary::asin<T>, a);
    unary("acos", elementary::acos<T>, elementary::acos<T>, a);
    unary("atan", elementary::atan<T>, elementary::atan<T>, wide);
    binary("pow", elementary::pow<T>, elementary::pow<T>, a, b);
    binary("atan2", elementary::atan2<T>, elementary::atan2<T>, wide, b);
    constexpr std::size_t side = 64;
    const MatrixView<T> left(a.span(), side, side), right(b.span(), side, side);
    const VectorView<T> x = b.span().first(side);
    measure<T>("sum", n, [&] { return linalg::sum<T>(b); }, quick);
    measure<T>("dot", n, [&] { return linalg::dot<T>(a, b); }, quick);
    measure<T>("norm", n, [&] { return linalg::norm<T>(b); }, quick);
    measure<T>("matvec", side, [&] { return linalg::matvec(left, x)[0]; }, quick);
    measure<T>("matmul", side, [&] { return linalg::matmul(left, right)(0, 0); }, quick);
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
