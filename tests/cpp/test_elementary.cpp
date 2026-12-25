#include <radix/elementary.hpp>
#include "check.hpp"
#include "elementary/sqrt_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <limits>

namespace el = radix::elementary;

template<radix::Real T>
bool close(T actual, T expected) {
    return actual == expected ||
        std::abs(actual - expected) <= 6 * std::numeric_limits<T>::epsilon() * std::abs(expected);
}

template<radix::Real T>
void test_functions() {
    using L = std::numeric_limits<T>;
    const T inf = L::infinity(), nan = L::quiet_NaN();
    check(std::isnan(el::log(T{-1})) && el::log(T{0}) == -inf, "log domain");
    check(el::exp(-inf) == 0 && el::exp(inf) == inf, "exp infinities");
    check(el::log1p(-T{1}) == -inf && el::expm1(-inf) == -1, "shifted functions");
    check(el::pow(nan, T{0}) == 1 && el::pow(T{1}, nan) == 1, "power identities");
    check(std::isnan(el::pow(T{-2}, T{0.5})) && el::pow(-T{0}, T{-3}) == -inf, "power signs");
    check(std::signbit(el::sin(-T{0})) && std::signbit(el::atan(-T{0})), "signed zero");
    check(std::isnan(el::cos(inf)) && std::isnan(el::asin(T{2})), "trig domains");
    check(el::atan2(-T{0}, -T{0}) == -std::atan2(T{0}, -T{0}), "atan2 signed quadrant");
    const T x[] = {T{1}, T{2}, T{4}}, y[] = {T{-2}};
    check(el::pow<T>(x, y)[2] == T{0.0625}, "broadcast pow");
    check(el::log2<T>(x)[2] == 2 && el::log10(T{100}) == 2, "log bases");
    check(el::exp2(T{-1}) == T{0.5}, "exp2");
    // MPFR reference values. Some libm implementations lose the quadrant
    // for large arguments when the compiler combines sin and cos.
    const auto trig_case = [](T x, T s, T c, T t) {
        check(close(el::sin(x), s), "large sine");
        check(close(el::cos(x), c), "large cosine");
        check(close(el::tan(x), t), "large tangent");
    };
    trig_case(T{1048576}, static_cast<T>(0x1.526ccb2fc8656p-2),
              static_cast<T>(0x1.e33ada92fe2aep-1), static_cast<T>(0x1.6692e5779206fp-2));
    if constexpr (std::same_as<T, float>)
        trig_case(L::max(), -0x1.0b3366p-1f, 0x1.b4bf2cp-1f, -0x1.393d94p-1f);
    else {
        // MPFR regressions for the old single-word exponential reconstruction.
        check(el::exp(1.) == 0x1.5bf0a8b145769p+1, "exp one");
        check(el::exp2(.5) == 0x1.6a09e667f3bcdp+0, "exp2 half");
        check(el::expm1(0x1.fffffffffffffp-2) == 0x1.4c2531c3c0d37p-1, "expm1 below half");
        check(el::exp(0x1p-53) == 0x1.0000000000001p0, "exp at the first midpoint");
        check(el::expm1(0x1p-52) == 0x1.0000000000001p-52, "expm1 at the first midpoint");
        check(el::exp2(-1075.) == 0 &&
              el::exp2(std::nextafter(-1075., 0.)) == L::denorm_min(), "exp2 underflow");
        check(el::expm1(-L::denorm_min()) == -L::denorm_min() &&
              std::signbit(el::expm1(-0.)), "expm1 tiny and signed zero");
        // Both signs, a carry into the next binade, and a scalar tail.
        const double grid[] = {-33./64, -1./64, 1./64, 63./64, -1022. + 1./64};
        const double nearest[] = {0x1.6623882552225p-1, 0x1.fa7c1819e90d8p-1,
                                  0x1.02c9a3e778061p+0, 0x1.fa7c1819e90d8p+0,
                                  0x1.02c9a3e778061p-1022};
        const auto batch = el::exp2<double>(grid);
        for (std::size_t i = 0; i < batch.size(); ++i) {
            check(el::exp2(grid[i]) == nearest[i] && batch[i] == nearest[i], "exp2 grid midpoint");
        }
        const double mid = -1075.;
        check(el::pow(2., mid) == 0 && el::pow(2., std::nextafter(mid, 0.)) == L::denorm_min(),
              "power at half the smallest subnormal");
        check(el::pow(0x1.ffffffff60697p-1, 0x1.2ad28f9d5155cp+43) == L::denorm_min(),
              "power just above half the smallest subnormal");
        trig_case(L::max(), 0x1.452fc98b34e97p-8, -0x1.fffe62ecfab75p-1, -0x1.4530cfe729484p-8);
        // This representable number is within 7e-19 radians of 29*pi/2.
        trig_case(0x1.6c6cbc45dc8dep+5, 1., -0x1.6d61b58c99c43p-61, -0x1.66b9ebc4850c6p+60);
    }
    for (const T a : {T{0.125}, T{0.5}, T{1}, T{5}, T{100}}) {
        check(close(el::sin(a), std::sin(a)), "sin reduction");
        check(close(el::cos(-a), std::cos(-a)), "cos reduction");
        check(close(el::tan(a), std::tan(a)), "tan reduction");
        check(close(el::atan(a), std::atan(a)), "atan");
        check(close(el::log(a), std::log(a)), "log");
        if (a <= 1) {
            check(close(el::asin(a), std::asin(a)), "asin");
            check(close(el::acos(a), std::acos(a)), "acos");
            check(close(el::exp(a), std::exp(a)), "exp");
        }
    }
}

template<radix::Real T, class UInt>
void test_sqrt() {
    using Limits = std::numeric_limits<T>;
    check(std::signbit(el::sqrt(-T{0})), "sqrt(-0)");
    check(std::isnan(el::sqrt(T{-1})), "sqrt(-1)");
    check(std::isnan(el::sqrt(Limits::quiet_NaN())), "sqrt(NaN)");
    const T boundaries[] = {0, 1, 2, 4, Limits::denorm_min(), Limits::min(),
                            Limits::max(), Limits::infinity()};
    const auto roots = el::sqrt<T>(boundaries);
    static_assert(std::same_as<decltype(roots), const radix::Buffer<T>>);
    check(radix::memory::is_aligned(roots.data()), "aligned square roots");
    for (std::size_t i = 0; i < roots.size(); ++i)
        check(roots[i] == std::sqrt(boundaries[i]), "sqrt boundary");
    std::mt19937_64 rng(2026);
    for (int i = 0; i < 50000; ++i) {
        const auto bits = static_cast<UInt>(static_cast<UInt>(rng()) >> 1);
        const T x = std::bit_cast<T>(bits);
        if (std::isfinite(x)) {
            const T exact = el::detail::digit_sqrt(x);
            check(exact == std::sqrt(x) && el::sqrt(x) == exact, "sqrt random bits");
        }
    }
}

void test_float_midpoints() {
    // Binary32 inputs near output rounding breaks. Independent MPFR
    // lower and upper evaluations agree on each rounded value.
    check(el::exp(-0x1.b75242p+0f) == 0x1.70293p-3f, "exp midpoint");
    check(el::exp2(-0x1.ac6f1ap-1f) == 0x1.1ea9ep-1f, "exp2 midpoint");
    check(el::pow(0x1.914b76p-1f, 0x1.3b8f08p-8f) == 0x1.ff6654p-1f, "pow midpoint");
    check(el::sin(0x1.95fd4ap+11f) == -0x1.e34b54p-2f, "sin midpoint");
    check(el::cos(-0x1.360ceap+9f) == -0x1.6c3b66p-2f, "cos midpoint");
    check(el::tan(0x1.4547a2p+8f) == -0x1.fd6de6p+2f, "tan midpoint");
}

int main() {
    test_sqrt<float, std::uint32_t>();
    test_sqrt<double, std::uint64_t>();
    test_functions<float>();
    test_functions<double>();
    test_float_midpoints();
}
