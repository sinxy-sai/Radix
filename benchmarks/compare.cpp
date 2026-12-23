// Native, paired measurements. Python only supplies the MPFR test inputs.
#include <radix/radix.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using radix::Buffer;
using radix::VectorView;
using Clock = std::chrono::steady_clock;
volatile double sink;
bool interleave = false;

// The controller alternates versions between batches of the same case.
// The first token also covers calibration. All pipe I/O is outside timing.
void wait_for_turn() {
    if (std::cin.get() != '.') throw std::runtime_error("lost benchmark controller");
}

// The comparison driver also builds against installed, pre-dispatch v0.3 headers.
const char* backend_name() {
#if __has_include(<radix/core/backend.hpp>)
    return radix::backend::name();
#else
    return "scalar";
#endif
}

bool fma_enabled() {
#ifdef RADIX_COMPARE_HAS_FMA_QUERY
    return radix::backend::fma_enabled();
#else
    return false;
#endif
}

template<class T>
struct Operation {
    using Scalar = T (*)(T, T);
    using Batch = Buffer<T> (*)(VectorView<T>, VectorView<T>);
    std::string_view name;
    Scalar native, standard;
    Batch batch, baseline;
};

// Both batch paths allocate one zero-initialized Radix buffer and return it.
// Standard expressions can be inlined/vectorized in the baseline loop.
template<class T>
const Operation<T>* operations() {
    using namespace radix;
#define UNARY(ns, fn, expr)                                                             \
    {#fn, [](T x, T) { return ns::fn(x); }, [](T x, T) { return expr; },                \
     [](VectorView<T> a, VectorView<T>) { return ns::fn<T>(a); },                       \
     [](VectorView<T> a, VectorView<T>) {                                               \
        Buffer<T> out(a.size());                                                        \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i]; out[i] = expr; }       \
        return out; }}
#define BINARY(ns, fn, expr)                                                            \
    {#fn, [](T x, T y) { return ns::fn(x, y); }, [](T x, T y) { return expr; },         \
     [](VectorView<T> a, VectorView<T> b) { return ns::fn<T>(a, b); },                   \
     [](VectorView<T> a, VectorView<T> b) {                                              \
        Buffer<T> out(a.size());                                                         \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i], y = b[i]; out[i] = expr; } \
        return out; }}
    static const Operation<T> table[]{
        UNARY(arithmetic, abs, std::abs(x)),
        UNARY(arithmetic, trunc, std::trunc(x)),
        UNARY(arithmetic, floor, std::floor(x)),
        UNARY(arithmetic, ceil, std::ceil(x)),
        UNARY(arithmetic, round, std::round(x)),
        BINARY(arithmetic, add, x + y),
        BINARY(arithmetic, subtract, x - y),
        BINARY(arithmetic, multiply, x * y),
        BINARY(arithmetic, divide, x / y),
        BINARY(arithmetic, fmod, std::fmod(x, y)),
        UNARY(elementary, sqrt, std::sqrt(x)),
        UNARY(elementary, exp, std::exp(x)),
        UNARY(elementary, expm1, std::expm1(x)),
        UNARY(elementary, exp2, std::exp2(x)),
        UNARY(elementary, log, std::log(x)),
        UNARY(elementary, log1p, std::log1p(x)),
        UNARY(elementary, log2, std::log2(x)),
        UNARY(elementary, log10, std::log10(x)),
        UNARY(elementary, sin, std::sin(x)),
        UNARY(elementary, cos, std::cos(x)),
        UNARY(elementary, tan, std::tan(x)),
        UNARY(elementary, asin, std::asin(x)),
        UNARY(elementary, acos, std::acos(x)),
        UNARY(elementary, atan, std::atan(x)),
        BINARY(elementary, pow, std::pow(x, y)),
        BINARY(elementary, atan2, std::atan2(x, y)),
        {}
    };
#undef BINARY
#undef UNARY
    return table;
}

template<class T>
void apply(typename Operation<T>::Scalar fn, VectorView<T> a, VectorView<T> b, T* out) {
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = fn(a[i], b[i]);
}

template<class T>
bool evaluate(std::string_view name, std::size_t n) {
    for (auto op = operations<T>(); !op->name.empty(); ++op) {
        if (op->name != name) continue;
        Buffer<T> a(n), b(n), out(n);
        const auto bytes = static_cast<std::streamsize>(n * sizeof(T));
        std::cin.read(reinterpret_cast<char*>(a.data()), bytes);
        std::cin.read(reinterpret_cast<char*>(b.data()), bytes);
        if (!std::cin) return false;
        for (const auto fn : {op->native, op->standard}) {
            apply<T>(fn, a, b, out.data());
            std::cout.write(reinterpret_cast<const char*>(out.data()), bytes);
        }
        const auto batch = op->batch(a, b);
        std::cout.write(reinterpret_cast<const char*>(batch.data()), bytes);
        return static_cast<bool>(std::cout);
    }
    return false;
}

template<class F>
double elapsed(F f, int count) {
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) sink = f(i);
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

template<class F>
int calibrate(F f, bool quick) {
    int count = 1;
    elapsed(f, 3);
    while (elapsed(f, count) < (quick ? 2e5 : 2e6) && count < (1 << 18)) count *= 2;
    return count;
}

template<class F, class G>
void pair(F f, G g, int bits, std::string_view op, const char* mode, int n, bool quick) {
    if (interleave) wait_for_turn();
    const int fc = calibrate(f, quick), gc = calibrate(g, quick);
    const int repeats = quick ? 3 : 9;
    std::vector<double> a(repeats), b(repeats);
    for (int k = 0; k < repeats; ++k) {
        if (interleave && k != 0) {
            std::cout << ".\n" << std::flush;
            wait_for_turn();
        }
        if (k % 2 == 0) a[k] = elapsed(f, fc) / fc / n;
        b[k] = elapsed(g, gc) / gc / n;
        if (k % 2 != 0) a[k] = elapsed(f, fc) / fc / n;
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::cout << RADIX_VERSION << ',' << RADIX_BUILD_ID << ',' << backend_name() << ','
              << fma_enabled() << ',' << bits << ',' << op << ','
              << mode << ',' << n << ',' << repeats << ',' << a[repeats / 2] << ','
              << b[repeats / 2] << ',' << a[0] << ',' << b[0] << '\n';
}

// Three adjacent inputs per function, generated by accuracy.rounding.trig_edges.
// The output is within 2^-40 spacings of a midpoint. Time the public scalar
// entry point, including any high-precision work triggered by the input.
void run_midpoints() {
    constexpr double s = 0x1.7137449123ef6p-26, t = 0x1.d12ed0af1a27fp-27;
    constexpr int n = 3;
    Buffer<double> a(n), b(n), out(n);
    for (auto op = operations<double>(); !op->name.empty(); ++op) {
        const auto name = op->name;
        double center;
        if (name == "sin" || name == "asin") center = s;
        else if (name == "cos") center = 0x1.6a09e667f3bcdp-27;
        else if (name == "acos") center = -0x1.cb3b399d747f2p-55;
        else if (name == "tan" || name == "atan" || name == "atan2") center = t;
        else continue;
        a[0] = std::nextafter(center, -1.);
        a[1] = center;
        a[2] = std::nextafter(center, 1.);
        b[0] = b[1] = b[2] = 1.;
        pair([&](int i) { apply<double>(op->native, a, b, out.data()); return out[i % n]; },
             [&](int i) { apply<double>(op->standard, a, b, out.data()); return out[i % n]; },
             64, name, "midpoint", n, false);
    }
}

template<class T>
void run(std::string_view mode) {
    const bool quick = mode == "--quick", chain = mode == "--chain";
    const bool nearby = mode == "--near", entry = mode == "--entry";
    const bool large = mode == "--large";
    constexpr int n = 4096, bits = sizeof(T) * 8;
    Buffer<T> a(n), b(n), out(n);
    for (auto op = operations<T>(); !op->name.empty(); ++op) {
        std::mt19937 rng(2026);
        const auto name = op->name;
        if (large && name != "sin" && name != "cos" && name != "tan") continue;
        const bool short_path = name.starts_with("exp") || name == "sin" || name == "cos" ||
                                name == "tan" || name == "atan" || name == "log1p" || name == "pow";
        const bool near_path = short_path || name.starts_with("log");
        const bool elementary = near_path || name == "sqrt" || name == "asin" ||
                                name == "acos" || name == "atan2";
        if ((entry && !short_path) || (nearby && !near_path) ||
            ((chain || mode == "--elementary") && !elementary)) continue;
        for (int i = 0; i < n; ++i) {
            const T u = static_cast<T>((rng() % 65535 + 1) / 65536.0);
            const T v = static_cast<T>((rng() % 65535 + 1) / 65536.0);
            a[i] = T{16} * u - T{8};
            if (large) {
                // Include both the two-step reduction and the fixed-point path.
                const int exponent = i % 2 ? 12 + (i / 2) % 8 : 20 + (i / 2) % 1004;
                a[i] = std::ldexp((v < T{0.5} ? -1 : 1) * (1 + u), exponent);
            }
            b[i] = (v < T{0.5} ? T{-1} : T{1}) * (v * T{3} + T{0.125});
            if (name == "sqrt" || name.starts_with("log") || name == "pow") a[i] = T{8} * u;
            if (name == "asin" || name == "acos" || name == "log1p") a[i] = T{2} * u - T{1};
            if (nearby) {
                // Keep the reduced arguments small. Powers use the same
                // varying exponents as the ordinary throughput benchmark.
                const T d = (u - T{0.5}) * T{0x1p-7};
                a[i] = name == "pow" || (name.starts_with("log") && name != "log1p")
                         ? T{1} + d : d;
            }
            if (chain && a[i] == 0) a[i] = T{0x1p-15};
            // Time public entry, dispatch and a trivial kernel branch, with
            // the same indirect caller as the regular throughput benchmark.
            if (entry) {
                if (name == "pow") b[i] = 1;
                else a[i] *= T{0x1p-80};
            }
        }
        if (chain) {
            // Force a loop-carried dependency while keeping exactly the same
            // inputs on both paths. Check the perturbation before timing.
            const auto dependent = [&](typename Operation<T>::Scalar fn) {
                T previous = 0;
                for (int i = 0; i < n; ++i)
                    previous = fn(a[i] + previous * T{0x1p-100}, b[i]);
                return previous;
            };
            for (const auto fn : {op->native, op->standard}) {
                T previous = 0;
                for (int i = 0; i < n; ++i) {
                    if (a[i] + previous * T{0x1p-100} != a[i])
                        throw std::runtime_error("dependency changed a benchmark input");
                    previous = fn(a[i], b[i]);
                }
            }
            pair([&](int) { return dependent(op->native); },
                 [&](int) { return dependent(op->standard); }, bits, name, "chain", n, quick);
            continue;
        }
        // The same indirect invocation and preallocated output on both scalar paths.
        pair([&](int i) { apply<T>(op->native, a, b, out.data()); return out[i % n]; },
             [&](int i) { apply<T>(op->standard, a, b, out.data()); return out[i % n]; },
             bits, name, entry ? "entry" : nearby ? "near" : large ? "large" : "scalar", n, quick);
        if (nearby || entry || large) continue;
        pair([&](int i) { return op->batch(a, b)[i % n]; },
             [&](int i) { return op->baseline(a, b)[i % n]; },
             bits, name, "array", n, quick);
    }
}
}  // namespace

int main(int argc, char** argv) {
    interleave = argc > 1 && std::string_view(argv[1]) == "--interleave";
    const int index = interleave ? 2 : 1;
    if (argc > index + 1) return 2;
    const std::string_view mode = argc > index ? argv[index] : "";
    if (mode == "--eval") {
        if (interleave) return 2;
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        std::string name;
        int bits;
        std::size_t n;
        while (std::cin >> name >> bits >> n) {
            if (std::cin.get() != '\n' || !n || n > 10000000) return 2;
            if (bits == 32 ? !evaluate<float>(name, n) : bits != 64 || !evaluate<double>(name, n))
                return 2;
        }
        return std::cin.eof() ? 0 : 2;
    }
    if (!mode.empty() && mode != "--quick" && mode != "--chain" && mode != "--near" &&
        mode != "--entry" && mode != "--elementary" && mode != "--large" && mode != "--midpoint") return 2;
    std::cout << std::setprecision(10)
              << "version,compiler,backend,fma,bits,op,mode,n,repeats,radix_ns,std_ns,radix_min,std_min\n";
    if (mode.empty() || mode == "--quick") run<float>(mode);
    if (mode == "--midpoint") run_midpoints();
    else run<double>(mode);
}
