// Build this driver unchanged against both installed versions of Radix.
// A resolved CBLAS entry point is passed in by Python. The timed loop,
// including all calls to that entry point, runs entirely in native code.
#include <radix/linalg.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

enum Op { sum, dot, norm, matvec, matmul };
using Symbol = void (*)();

template<class Fn>
double measure(int iterations, Fn call) {
    using Clock = std::chrono::steady_clock;
    if (!iterations) {
        call();
        return 0;
    }
    volatile double sink = 0;
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) sink = call();
    const auto stop = Clock::now();
    (void)sink;
    return std::chrono::duration<double, std::nano>(stop - start).count() / iterations;
}

template<class T>
double run_radix(int op, std::size_t n, const T* a, const T* b, T* out, int count, std::size_t k) {
    namespace la = radix::linalg;
    using V = radix::VectorView<T>;
    using M = radix::MatrixView<T>;
    switch (op) {
        case sum: return measure(count, [&] { return *out = la::sum<T>(V(a, n)); });
        case dot: return measure(count, [&] { return *out = la::dot<T>(V(a, n), V(b, n)); });
        case norm: return measure(count, [&] { return *out = la::norm<T>(V(a, n)); });
        case matvec: return measure(count, [&] {
            const auto v = la::matvec(M(V(a, n*n), n, n), V(b, n));
            if (!count) std::copy_n(v.data(), n, out);
            return v[0];
        });
        case matmul: return measure(count, [&] {
            const auto m = la::matmul(M(V(a, n*k), n, k), M(V(b, k*n), k, n));
            if (!count) std::copy_n(m.data(), n*n, out);
            return m(0, 0);
        });
        default: return -1;
    }
}

template<class T, class I>
double run_blas(int op, I n, const T* a, const T* b, T* out, int count, Symbol symbol, I k) {
    constexpr int row_major = 101, no_transpose = 111;
    using Dot = T (*)(I, const T*, I, const T*, I);
    using Norm = T (*)(I, const T*, I);
    using Gemv = void (*)(int, int, I, I, T, const T*, I, const T*, I, T, T*, I);
    using Gemm = void (*)(int, int, int, I, I, I, T, const T*, I, const T*, I, T, T*, I);
    switch (op) {
        case dot: return measure(count, [&] {
            return *out = reinterpret_cast<Dot>(symbol)(n, a, 1, b, 1);
        });
        case norm: return measure(count, [&] {
            return *out = reinterpret_cast<Norm>(symbol)(n, a, 1);
        });
        case matvec: return measure(count, [&] {
            reinterpret_cast<Gemv>(symbol)(row_major, no_transpose, n, n, 1, a, n, b, 1, 0, out, 1);
            return *out;
        });
        case matmul: return measure(count, [&] {
            reinterpret_cast<Gemm>(symbol)(row_major, no_transpose, no_transpose, n, n, k, 1,
                                           a, k, b, n, 0, out, n);
            return *out;
        });
        default: return -1; // BLAS asum is not a signed sum.
    }
}

template<class T>
double run(int op, int n, const void* x, const void* y, void* z, int count, Symbol fn, int bits, int k) {
    const auto a = static_cast<const T*>(x), b = static_cast<const T*>(y);
    auto out = static_cast<T*>(z);
    if (!fn) return run_radix<T>(op, n, a, b, out, count, k);
    if (bits == 64) return run_blas<T, std::int64_t>(op, n, a, b, out, count, fn, k);
    return run_blas<T, std::int32_t>(op, n, a, b, out, count, fn, k);
}

}  // namespace

EXPORT double time_linalg(int bits, int op, int n, const void* a, const void* b, void* out,
                          int count, Symbol fn, int integer_bits) noexcept {
    try {
        if (bits == 32) return run<float>(op, n, a, b, out, count, fn, integer_bits, n);
        return run<double>(op, n, a, b, out, count, fn, integer_bits, n);
    } catch (...) {
        return -1;
    }
}

EXPORT double time_depth(int bits, int n, int k, const void* a, const void* b, void* out,
                         int count, Symbol fn, int integer_bits) noexcept {
    try {
        if (bits == 32) return run<float>(matmul, n, a, b, out, count, fn, integer_bits, k);
        return run<double>(matmul, n, a, b, out, count, fn, integer_bits, k);
    } catch (...) {
        return -1;
    }
}
