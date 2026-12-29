// Native, paired measurements. Python only supplies the MPFR test inputs.
#include <radix/radix.hpp>
#if __has_include("core/memory/buffer_access.hpp")
#include "core/memory/buffer_access.hpp"
#elif __has_include("core/buffer_access.hpp")
#include "core/buffer_access.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numbers>
#include <complex>
#include <span>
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
Buffer<T> overwrite(std::size_t n) {
#if __has_include("core/memory/buffer_access.hpp") || __has_include("core/buffer_access.hpp")
    return radix::memory::detail::BufferAccess::output<T>(n);
#else
    // When compiling against older installed SDKs only the owning
    // constructor is available. Use --loops for allocation-free comparisons.
    return Buffer<T>(n);
#endif
}

template<class T>
struct Operation {
    using Scalar = T (*)(T, T);
    using Batch = Buffer<T> (*)(VectorView<T>, VectorView<T>);
    std::string_view name;
    Scalar native, standard;
    Batch batch, baseline;
    using Loop = void (*)(VectorView<T>, VectorView<T>, std::span<T>);
    Loop direct, reference, reuse;
};

// Both loops overwrite every element. Skip value initialization on both sides.
// Standard expressions can be inlined/vectorized in the baseline loop.
template<class T>
const Operation<T>* operations(bool extended = false) {
    using namespace radix;
#if defined(RADIX_COMPARE_PATHS) || defined(RADIX_COMPARE_REUSE)
#define REUSE1(ns, fn) [](VectorView<T> a, VectorView<T>, std::span<T> out) { ns::fn##_into<T>(a, out); }
#define REUSE2(ns, fn) [](VectorView<T> a, VectorView<T> b, std::span<T> out) { ns::fn##_into<T>(a, b, out); }
#else
#define REUSE1(ns, fn) nullptr
#define REUSE2(ns, fn) nullptr
#endif
#define UNARY(ns, fn, expr)                                                                           \
    {#fn, [](T x, T) { return ns::fn(x); }, [](T x, T) { return expr; },                              \
     [](VectorView<T> a, VectorView<T>) { return ns::fn<T>(a); },                                     \
     [](VectorView<T> a, VectorView<T>) {                                                             \
        auto out = overwrite<T>(a.size());                                                            \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i]; out[i] = expr; }                     \
        return out; },                                                                                \
     [](VectorView<T> a, VectorView<T>, std::span<T> out) {                                           \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i]; out[i] = ns::fn(x); }                \
     },                                                                                               \
     [](VectorView<T> a, VectorView<T>, std::span<T> out) {                                           \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i]; out[i] = expr; }                     \
     }, REUSE1(ns, fn)}
#define BINARY(ns, fn, expr)                                                                          \
    {#fn, [](T x, T y) { return ns::fn(x, y); }, [](T x, T y) { return expr; },                       \
     [](VectorView<T> a, VectorView<T> b) { return ns::fn<T>(a, b); },                                \
     [](VectorView<T> a, VectorView<T> b) {                                                           \
        auto out = overwrite<T>(a.size());                                                            \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i], y = b[i]; out[i] = expr; }           \
        return out; },                                                                                \
     [](VectorView<T> a, VectorView<T> b, std::span<T> out) {                                         \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i], y = b[i]; out[i] = ns::fn(x, y); }   \
     },                                                                                               \
     [](VectorView<T> a, VectorView<T> b, std::span<T> out) {                                         \
        for (std::size_t i = 0; i < a.size(); ++i) { T x = a[i], y = b[i]; out[i] = expr; }           \
     }, REUSE2(ns, fn)}
#ifdef RADIX_COMPARE_PATHS
    static const Operation<T> extra[]{
        UNARY(arithmetic, negate, -x),
        UNARY(arithmetic, rint, std::rint(x)),
        BINARY(arithmetic, copysign, std::copysign(x, y)),
        BINARY(arithmetic, nextafter, std::nextafter(x, y)),
        BINARY(arithmetic, fmin, std::fmin(x, y)),
        BINARY(arithmetic, fmax, std::fmax(x, y)),
        BINARY(arithmetic, ieee_remainder, std::remainder(x, y)),
        BINARY(elementary, hypot, std::hypot(x, y)),
        UNARY(elementary, cbrt, std::cbrt(x)),
        UNARY(elementary, sinh, std::sinh(x)),
        UNARY(elementary, cosh, std::cosh(x)),
        UNARY(elementary, tanh, std::tanh(x)),
        UNARY(elementary, asinh, std::asinh(x)),
        UNARY(elementary, acosh, std::acosh(x)),
        UNARY(elementary, atanh, std::atanh(x)),
        {}
    };
    if (extended) return extra;
#else
    if (extended) throw std::runtime_error("extended kernels require the in-tree build");
#endif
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
#undef REUSE1
#undef REUSE2
#undef UNARY
    return table;
}

template<class T>
void apply(typename Operation<T>::Scalar fn, VectorView<T> a, VectorView<T> b, T* out) {
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = fn(a[i], b[i]);
}

template<class T>
bool evaluate(std::string_view name, std::size_t n, bool extended = false) {
    for (auto op = operations<T>(extended); !op->name.empty(); ++op) {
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
#ifdef RADIX_COMPARE_PATHS
    if (!extended) return evaluate<T>(name, n, true);
#endif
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

// The historical profile draws 16 fractional bits. Keep it comparable
// across releases and also exercise the full significand on (0,1).
template<class T>
T uniform_fraction(std::mt19937& rng) {
    constexpr int digits = std::numeric_limits<T>::digits;
    for (;;) {
        std::uint64_t u = rng();
        if constexpr (digits > 32) u = (u << 32) | rng();
        u >>= (digits > 32 ? 64 : 32) - digits;
        if (u) return std::ldexp(static_cast<T>(u), -digits);
    }
}

#if __has_include(<radix/elementary/complex.hpp>)
// Measure the scalar interfaces with identical indirect calls. For arrays,
// use the public into overload and a directly inlinable std::complex loop.
// C++20 has no complex exp2, expm1, log2 or log1p. Report the corresponding
// formulas separately from functions with direct standard overloads.
template<class R>
bool run_complex(std::span<const std::string_view> subset) {
    using namespace radix;
    using C = std::complex<R>;
    using ScalarFn = C (*)(C, C);
    using Loop = void (*)(VectorView<C>, VectorView<C>, std::span<C>);
    struct Case {
        std::string_view op;
        ScalarFn scalar, standard;
        Loop batch, reference;
        bool derived;
    };
#define COMPLEX_UNARY(ns, fn, expr, derived)                                                        \
    {#fn, [](C z, C) { return ns::fn(z); }, [](C z, C) { return expr; },                            \
     [](VectorView<C> a, VectorView<C>, std::span<C> out) { ns::fn##_into<C>(a, out); },            \
     [](VectorView<C> a, VectorView<C>, std::span<C> out) {                                         \
         for (std::size_t i = 0; i < a.size(); ++i) { const C z = a[i]; out[i] = expr; }           \
     }, derived}
#define COMPLEX_BINARY(ns, fn, expr)                                                                \
    {#fn, [](C z, C w) { return ns::fn(z, w); }, [](C z, C w) { return expr; },                     \
     [](VectorView<C> a, VectorView<C> b, std::span<C> out) { ns::fn##_into<C>(a, b, out); },       \
     [](VectorView<C> a, VectorView<C> b, std::span<C> out) {                                       \
         for (std::size_t i = 0; i < a.size(); ++i) { const C z = a[i], w = b[i]; out[i] = expr; } \
     }, false}
#define STANDARD_COMPLEX(fn) COMPLEX_UNARY(elementary, fn, std::fn(z), false)
    static constexpr Case cases[]{
        COMPLEX_UNARY(arithmetic, negate, -z, false),
        COMPLEX_UNARY(arithmetic, conj, std::conj(z), false),
        COMPLEX_BINARY(arithmetic, add, z+w),
        COMPLEX_BINARY(arithmetic, subtract, z-w),
        COMPLEX_BINARY(arithmetic, multiply, z*w),
        COMPLEX_BINARY(arithmetic, divide, z/w),
        STANDARD_COMPLEX(sqrt), STANDARD_COMPLEX(exp), STANDARD_COMPLEX(log), STANDARD_COMPLEX(log10),
        STANDARD_COMPLEX(sin), STANDARD_COMPLEX(cos), STANDARD_COMPLEX(tan),
        STANDARD_COMPLEX(asin), STANDARD_COMPLEX(acos), STANDARD_COMPLEX(atan),
        STANDARD_COMPLEX(sinh), STANDARD_COMPLEX(cosh), STANDARD_COMPLEX(tanh),
        STANDARD_COMPLEX(asinh), STANDARD_COMPLEX(acosh), STANDARD_COMPLEX(atanh),
        COMPLEX_BINARY(elementary, pow, std::pow(z, w)),
        COMPLEX_UNARY(elementary, exp2, std::exp(z*std::numbers::ln2_v<R>), true),
        COMPLEX_UNARY(elementary, expm1, std::exp(z)-R{1}, true),
        COMPLEX_UNARY(elementary, log2, std::log(z)/std::numbers::ln2_v<R>, true),
        COMPLEX_UNARY(elementary, log1p, std::log(z+R{1}), true),
    };
#undef STANDARD_COMPLEX
#undef COMPLEX_BINARY
#undef COMPLEX_UNARY
    for (const auto name : subset) {
        if (std::none_of(std::begin(cases), std::end(cases),
                         [&](const Case& entry) { return entry.op == name; })) {
            std::cerr << "Unknown complex operation " << name << '\n';
            return false;
        }
    }
    constexpr int n = 4096, bits = sizeof(R)*8;
    Buffer<C> a(n), b(n), out(n);
    std::mt19937 rng(2026);
    const auto draw = [&] { return R{4}*uniform_fraction<R>(rng)-R{2}; };
    for (int i = 0; i < n; ++i) {
        a[i] = C{draw(), draw()};
        b[i] = C{draw(), draw()};
    }
    const auto read = [&](int i) { return out[i % n].real() + out[i % n].imag(); };
    for (const auto& test : cases) {
        if (!subset.empty() && std::find(subset.begin(), subset.end(), test.op) == subset.end()) continue;
        pair([&](int i) { apply<C>(test.scalar, a, b, out.data()); return read(i); },
             [&](int i) { apply<C>(test.standard, a, b, out.data()); return read(i); },
             bits, test.op, test.derived ? "formula_scalar" : "scalar", n, false);
        pair([&](int i) { test.batch(a, b, out.span()); return read(i); },
             [&](int i) { test.reference(a, b, out.span()); return read(i); },
             bits, test.op, test.derived ? "formula_reuse" : "reuse", n, false);
    }
    return true;
}
#endif

template<class T>
void run(std::string_view mode, std::span<const std::string_view> subset) {
    const bool quick = mode == "--quick", chain = mode == "--chain";
    const bool nearby = mode == "--near", entry = mode == "--entry";
    const bool large = mode == "--large", small = mode == "--small32";
    constexpr int n = 4096, bits = sizeof(T) * 8;
    Buffer<T> a(n), b(n), out(n);
    for (auto op = operations<T>(mode == "--extended"); !op->name.empty(); ++op) {
        std::mt19937 rng(2026);
        const auto name = op->name;
        if (!subset.empty() && std::find(subset.begin(), subset.end(), name) == subset.end()) continue;
        if (small && !name.starts_with("log") && name != "expm1" &&
            name != "sin" && name != "tan" && name != "asin" && name != "atan") continue;
        if (large && name != "sin" && name != "cos" && name != "tan") continue;
        const bool short_path = name.starts_with("exp") || name == "sin" || name == "cos" ||
                                name == "tan" || name == "atan" || name == "log1p" || name == "pow";
        const bool near_path = short_path || name.starts_with("log");
        const bool elementary = near_path || name == "sqrt" || name == "asin" ||
                                name == "acos" || name == "atan2";
        if ((entry && !short_path) || (nearby && !near_path) ||
            ((chain || mode == "--elementary") && !elementary)) continue;
        for (int i = 0; i < n; ++i) {
            const T u = mode == "--random" ? uniform_fraction<T>(rng) :
                static_cast<T>((rng() % 65535 + 1) / 65536.0);
            const T v = mode == "--random" ? uniform_fraction<T>(rng) :
                static_cast<T>((rng() % 65535 + 1) / 65536.0);
            a[i] = T{16} * u - T{8};
            if (large) {
                // Include both the two-step reduction and the fixed-point path.
                const int exponent = i % 2 ? 12 + (i / 2) % 8 : 20 + (i / 2) % 1004;
                a[i] = std::ldexp((v < T{0.5} ? -1 : 1) * (1 + u), exponent);
            }
            b[i] = (v < T{0.5} ? T{-1} : T{1}) * (v * T{3} + T{0.125});
            if (name == "sqrt" || name.starts_with("log") || name == "pow") a[i] = T{8} * u;
            if (name == "asin" || name == "acos" || name == "log1p") a[i] = T{2} * u - T{1};
            if (name == "atanh") a[i] = T{2} * u - T{1};
            if (name == "acosh") a[i] = T{8} * u + T{1};
            if (small) {
                const T d = (T{2} * u - T{1}) * (name.starts_with("log") || name == "expm1"
                                                    ? T{0x1p-10} : T{0x1p-5});
                a[i] = name.starts_with("log") && name != "log1p" ? T{1} + d : d;
            }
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
        if (mode == "--loops" || mode == "--reuse" || small) {
            const auto fn = mode == "--reuse" ? op->reuse : op->direct;
            if (!fn) throw std::runtime_error("reuse requires the in-tree dev14 build");
            pair([&](int i) { fn(a, b, out.span()); return out[i % n]; },
                 [&](int i) { op->reference(a, b, out.span()); return out[i % n]; },
                 bits, name, small ? "small32" : mode == "--loops" ? "loops" : "reuse", n, false);
            continue;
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
#ifdef RADIX_COMPARE_PATHS
// A separate schema keeps ns/call out of the ns/element comparisons.
// Allocation includes destruction and reuse by the thread-local allocator.
template<class T>
void costs() {
    namespace be = radix::backend;
    namespace ar = radix::arithmetic;
    constexpr unsigned bits = sizeof(T) * 8;
    for (unsigned n : {4u, 16u, 64u, 4096u, 262144u}) {
        Buffer<T> a(n), b(n), c(n), tmp(n), out(n);
        for (unsigned i = 0; i < n; ++i) {
            a[i] = T(1) + T(i % 300) / T(300);
            b[i] = T(1) / a[i];
            c[i] = T(-.25);
        }
        const auto time = [&](const char* op, const char* label, auto fn) {
            const int count = calibrate(fn, false);
            std::array<double, 9> samples{};
            for (auto& ns : samples) ns = elapsed(fn, count) / count;
            std::sort(samples.begin(), samples.end());
            const auto id = be::operation(op);
            std::cout << bits << ',' << n << ',' << be::cpu_profile() << ',' << op << ','
                      << be::kernel_name(be::select(id, bits, n)) << ',' << label << ',' << samples[4] << '\n';
        };
        time("none", "overwrite_alloc", [&](int) {
            auto buf = overwrite<T>(n);
            return buf.data() != nullptr;
        });
        time("none", "zero_alloc", [&](int i) { return Buffer<T>(n)[i % n]; });
        for (auto op = operations<T>(); !op->name.empty(); ++op) {
            if (op->name != "log" && op->name != "add" && op->name != "sin" &&
                op->name != "exp" && op->name != "cos" && op->name != "tan") continue;
            const auto id = be::operation(op->name);
            time(op->name.data(), "select", [&](int) { return static_cast<int>(be::select(id, bits, n)); });
            time(op->name.data(), "owning", [&](int i) { return op->batch(a, b)[i % n]; });
            time(op->name.data(), "reuse", [&](int i) { op->reuse(a, b, out.span()); return out[i % n]; });
        }
        time("multiply_add", "two_pass", [&](int i) {
            ar::multiply_into<T>(a, b, tmp.span());
            ar::add_into<T>(tmp, c, out.span());
            return out[i % n];
        });
        time("multiply_add", "one_pass", [&](int i) {
            ar::multiply_add_into<T>(a, b, c, out.span());
            return out[i % n];
        });
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    interleave = argc > 1 && std::string_view(argv[1]) == "--interleave";
    const int index = interleave ? 2 : 1;
    const auto token = [&](int i) { return i < argc ? std::string_view(argv[i]) : std::string_view{}; };
    const auto mode = token(index) == "--ops" ? std::string_view{} : token(index);
    const auto options = index + int(!mode.empty());
    std::vector<std::string_view> subset;
    if (options < argc) {
        if (token(options) != "--ops" || options + 1 == argc ||
            (!mode.empty() && mode != "--random" && mode != "--extended" && mode != "--quick" &&
             mode != "--complex")) return 2;
        for (int i = options + 1; i < argc; ++i) {
            auto op = operations<float>(mode == "--extended");
            while (!op->name.empty() && op->name != token(i)) ++op;
            if ((mode != "--complex" && op->name.empty()) ||
                std::find(subset.begin(), subset.end(), token(i)) != subset.end()) {
                std::cerr << "Unknown or repeated operation " << token(i) << '\n';
                return 2;
            }
            subset.push_back(token(i));
        }
    }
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
#ifdef RADIX_COMPARE_PATHS
    if (mode == "--costs" && !interleave) {
        std::cout << std::setprecision(10)
                  << "bits,n,profile,op,kernel,measurement,ns_per_call\n";
        costs<float>();
        costs<double>();
        return 0;
    }
#endif
    if (!mode.empty() && mode != "--loops" && mode != "--reuse" && mode != "--small32" && mode != "--quick" && mode != "--chain" && mode != "--near" &&
        mode != "--entry" && mode != "--elementary" && mode != "--large" && mode != "--midpoint" &&
        mode != "--extended" && mode != "--random" && mode != "--complex") return 2;
    std::cout << std::setprecision(10)
              << "version,compiler,backend,fma,bits,op,mode,n,repeats,radix_ns,std_ns,radix_min,std_min\n";
    if (mode == "--complex") {
#if __has_include(<radix/elementary/complex.hpp>)
        return run_complex<float>(subset) && run_complex<double>(subset) ? 0 : 2;
#else
        std::cerr << "complex requires the public complex array overloads\n";
        return 2;
#endif
    }
    if (mode.empty() || mode == "--quick" || mode == "--loops" || mode == "--reuse" ||
        mode == "--small32" || mode == "--extended" || mode == "--random")
        run<float>(mode, subset);
    if (mode == "--small32") return 0;
    if (mode == "--midpoint") run_midpoints();
    else run<double>(mode, subset);
}
