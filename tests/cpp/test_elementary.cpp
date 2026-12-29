#include <radix/elementary.hpp>
#include "check.hpp"
#include "elementary/scalar/sqrt_kernel.hpp"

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
            const auto [m, e] = el::frexp(x);
            check(std::ldexp(m, e) == x && (x == 0 || (m >= T{.5} && m < T{1})), "binary split");
        }
    }
}

void test_hypot_midpoints() {
    // The first two square roots round to a binary32 midpoint in
    // binary64. Narrowing that midpoint directly misses in opposite
    // directions. The two integer right triangles are exact ties.
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float u = std::numeric_limits<float>::denorm_min();
    const float x[] = {0x1.0000e4p+0f, 0x1.000106p+0f, 16777215.f, 5823909.f,
                       nan, -inf, 3*u, -0.f, 0x1.fffffep127f};
    const float y[] = {0x1.6a0a88p-12f, 0x1.6a0aap-12f, 8192.f, 18444288.f,
                       inf, nan, 4*u, 0.f, 0x1.fffffep127f};
    const float expected[] = {0x1.0000e6p+0f, 0x1.000106p+0f, 16777216.f,
                              19341916.f, inf, inf, 5*u, 0.f, inf};
    auto batch = el::hypot<float>(x, y);
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const float scalar = el::hypot(-y[i], x[i]);
        check(scalar == expected[i] && !std::signbit(scalar), "hypot midpoint scalar");
        check(batch[i] == expected[i] && !std::signbit(batch[i]), "hypot midpoint batch");
    }
}

void test_float_midpoints() {
    check(el::sinpi(0x1.fffffffffffffp-3) == 0x1.6a09e667f3bccp-1, "predecessor of quarter turn");
    check(el::cospi(0x1.0000000000001p52) == -1., "last odd integer binade");
    check(el::cospi(0x1p60) == 1., "even integer");
    check(std::signbit(el::sinpi(-3.)), "signed integral turn");
    constexpr float unit = 0x1p-149f;
    for (const float sign : {1.f, -1.f}) {
        for (const int i : {1, 3, 5, 7, 0x7fffff, 0xfffffd, 0xffffff}) {
            const auto r = el::atan2(sign * (i * unit), 2.f);
            check(r == sign * ((i/2) * unit) && std::signbit(r) == (sign < 0), "atan2 binary32 midpoint");
        }
    }
    check(el::exp2(-150.f) == 0.f && std::signbit(el::pow(-4.f, -75.f)), "binary32 ties at zero");
    check(el::pow(4097.f, 2.f) == 16785408.f && el::pow(-257.f, 3.f) == -16974592.f, "binary32 dyadic ties");

    // Binary32 inputs near output rounding breaks. Independent MPFR
    // lower and upper evaluations agree on each rounded value.
    check(el::exp(-0x1.b75242p+0f) == 0x1.70293p-3f, "exp midpoint");
    check(el::exp2(-0x1.ac6f1ap-1f) == 0x1.1ea9ep-1f, "exp2 midpoint");
    check(el::pow(0x1.914b76p-1f, 0x1.3b8f08p-8f) == 0x1.ff6654p-1f, "pow midpoint");
    check(el::sin(0x1.33333p+13f) == -0x1.63f4bap-2f, "sin double rounding");
    check(el::log(0x1.2f1fd6p+3f) == 0x1.1fcbcep+1f, "log double rounding");
    check(el::exp2(0x1.853a6ep-9f) == 0x1.00870ap+0f, "exp2 double rounding");
    check(el::sin(0x1.95fd4ap+11f) == -0x1.e34b54p-2f, "sin midpoint");
    check(el::cos(-0x1.360ceap+9f) == -0x1.6c3b66p-2f, "cos midpoint");
    check(el::tan(0x1.4547a2p+8f) == -0x1.fd6de6p+2f, "tan midpoint");
}

template<radix::Real R>
void test_complex_functions() {
    using C = radix::Complex<R>;
    radix::Buffer<C> z(273);
    for (std::size_t i=0; i<z.size(); ++i) z[i] = C(R(i)/128-1, R(i)/512+R(.25));
    // Template deduction, explicit scalar calls and vector overloads must
    // all reach the same complex implementation.
    const auto compare = [&](auto scalar, auto direct, const auto& vector) {
        for (std::size_t i = 0; i < z.size(); ++i)
            check(scalar(z[i]) == direct(z[i]) && vector[i] == direct(z[i]), "complex hyperbolic overloads");
    };
    compare([](C x) { return el::sinh(x); }, [](C x) { return el::sinh<C>(x); },
            el::sinh<C>(z.span()));
    compare([](C x) { return el::cosh(x); }, [](C x) { return el::cosh<C>(x); },
            el::cosh<C>(z.span()));
    compare([](C x) { return el::tanh(x); }, [](C x) { return el::tanh<C>(x); },
            el::tanh<C>(z.span()));
    compare([](C x) { return el::asinh(x); }, [](C x) { return el::asinh<C>(x); },
            el::asinh<C>(z.span()));
    compare([](C x) { return el::acosh(x); }, [](C x) { return el::acosh<C>(x); },
            el::acosh<C>(z.span()));
    compare([](C x) { return el::atanh(x); }, [](C x) { return el::atanh<C>(x); },
            el::atanh<C>(z.span()));
    check(el::pow(C{}, C{}) == C(1), "complex zero exponent");
    check(el::pow(C{}, C(1, -1)) == C{}, "zero base with positive real exponent");
    const auto pole = el::pow(C{}, C(-1));
    check(pole.real() == std::numeric_limits<R>::infinity() && std::isnan(pole.imag()),
          "zero base with negative real exponent");
    const auto oscillating = el::pow(C{}, C(0, 1));
    check(std::isnan(oscillating.real()) && std::isnan(oscillating.imag()),
          "zero base with imaginary exponent");
    check(el::pow(C(1, 1), C(1, 1)) == C(R(0x1.18884016cf327p-2), R(0x1.2adad36b098a9p-1)),
          "complex power keeps both logarithm residuals");
    if constexpr (std::same_as<R, float>) {
        check(el::pow(C(1.25f, -1), C(9)) == C(0x1.0dfe24p6f, 0x1.cd8aep3f), "complex integer power tie");
    } else {
        check(el::pow(C(1, 0x1p-65), C(0x1p-65, -2)) == C(1, 0x1.5555555555555p-263),
              "complex power phase cancellation");
        check(el::pow(C(-.625, -1.5), C(15)) == C(-0x1.0123d6a44368fp9, 0x1.5436d8c3588eep10),
              "complex integer power tie");
    }
    const auto above = el::acos(C(1, R{})), below_cut = el::acos(C(1, -R{}));
    check(above == C{} && below_cut == C{} && std::signbit(above.imag()) && !std::signbit(below_cut.imag()),
          "complex acos distinguishes the two lips of the cut");
    const R least = std::numeric_limits<R>::denorm_min();
    const R eps = std::numeric_limits<R>::epsilon(), largest = std::numeric_limits<R>::max();
    check(el::exp(C(eps/2, least)) == C(1+eps, least), "complex exp above a rounding boundary");
    const C wide = el::pow(C(2), C(0, largest));
    if constexpr (std::same_as<R, float>) {
        check(wide == C(0x1.8a07e4p-1f, -0x1.46ee44p-1f), "float complex power phase reduction");
        check(el::cosh(C(0x1p-74f, 0x1p-76f)).imag() == least, "float cosh subnormal midpoint");
    } else {
        check(wide == C(0x1.cedaf85d0796ep-1, -0x1.b5c31ba408c70p-2), "complex power phase reduction");
        check(el::cosh(C(0x1p-537, 0x1p-538)).imag() == least, "cosh subnormal midpoint");
    }
    check(el::pow(C(-1), C(largest, R(-.5))) == C(R(0x1.33dedc855935fp+2)),
          "complex power keeps exact quadrants for huge exponents");
    check(el::atan(C(1, 3*least)).imag() == least && el::atanh(C(-3*least, 1)).real() == -least,
          "inverse tangent subnormal midpoint");
    check(el::sqrt(C(1, 3*least)) == C(1, least) &&
          el::sqrt(C(-1, -3*least)) == C(least, -1),
          "complex square root resolves the subnormal midpoint on both sides");
    const auto axis_root = el::sqrt(C(0, -least));
    check(axis_root.real() > 0 && axis_root.real() == -axis_root.imag(),
          "complex square root of the least imaginary subnormal");
    check(el::log(C(2, 3*least)).imag() == least &&
          el::log1p(C(1, -3*least)).imag() == -least,
          "complex log resolves an angle just below a subnormal midpoint");
    check(el::asinh(C(least, 1)).real() == std::sqrt(least), "asinh at a branch point");
    if constexpr (std::same_as<R, double>) {
        const auto next = std::nextafter(1., 0.);
        check(el::atan(C(next, 0x1p-80)).imag() == 0x1.0000000000001p-81 &&
              el::atanh(C(-0x1p-1000, next)).real() == -0x1.0000000000001p-1001,
              "inverse tangent resolves a midpoint beyond two words");
    }
    // The phase of 2^(i*2^80) is already lost by a binary64 product
    // with ln(2). These two components are independently rounded by MPC.
    const C value = el::exp2(C(0, R(0x1p80)));
    const C reference(R(0x1.b6dd4c3f36f70p-1), R(0x1.07b54aa982b88p-1));
    check(std::abs(value-reference) <= 2*std::numeric_limits<R>::epsilon(), "large imaginary exp2");
    const auto overflow = el::exp2(C(R(std::numeric_limits<R>::max_exponent), -R{}));
    check(std::isinf(overflow.real()) && overflow.imag() == 0 && std::signbit(overflow.imag()),
          "complex exp2 signed zero at overflow");
    const auto tiny = el::exp2(C(R(std::numeric_limits<R>::max_exponent), std::numeric_limits<R>::denorm_min()));
    check(std::isinf(tiny.real()) && tiny.imag() > 0 && tiny.imag() < 1, "complex exp2 scales small angles");
    if constexpr (std::same_as<R, double>) {
        // Compare the components independently. A single tolerance
        // on the complex norm can hide an entirely lost component.
        check(el::log2(C(.125, .25)) == C(-0x1.d6cb0f6865c8fp+0, 0x1.98e7356cf4f57p+0),
              "complex log2 retains the angle residual");
        check(el::log10(C(0x1.d4181a3e84754p+0, -0x1.be7ed13d8ec4cp-1)) ==
                  C(0x1.39f49aa78c706p-2, -0x1.8bd13ed774edcp-3),
              "complex log10 retains the angle residual");
        check(el::log(C(0., 0x1.fffffffffffffp-1)).real() == -0x1p-53, "log below the unit circle");
        check(el::log1p(C(-0x1p-121, 0x1p-60)) == C(0x1p-243, 0x1p-60), "complex log1p cancellation");
        check(el::log1p(C(0x1p-53, 0x1p-1022)).imag() == 0x1p-1022, "subnormal angle midpoint");
        check(el::tan(C(-0x1.0da5f112a1236p+0, -0x1.64b85f7e108f8p-2)) ==
                  C(-0x1.289afd4b098a4p+0, -0x1.0441898af3669p+0),
              "complex tan quotient rounding");
        check(el::tanh(C(0x1.d9823c0c88630p-2, 0x1.31dbdd17c2264p+0)) ==
                  C(0x1.7537b61568285p+0, 0x1.dff9789105e47p-1),
              "complex tanh quotient rounding");
        const auto saturated = el::tan(C(2., std::numeric_limits<double>::max()));
        check(saturated == C(0., 1.) && std::signbit(saturated.real()), "signed zero at tan saturation");
        // The first two terms of exp(x)*cos(y)-1 cancel exactly. The
        // remaining real part is about 2^-244, checked with 512-bit MPC.
        const auto cancel = el::expm1(C(0x1p-121, 0x1p-60));
        check(cancel == C(-0x1.5555555555555p-244, 0x1p-60), "complex expm1 cancellation");
        const auto scaled = el::exp(C(710., std::numeric_limits<double>::denorm_min()));
        check(std::isinf(scaled.real()) && scaled.imag() == 0x1.3e21a464507f9p-50,
              "complex exp scales a subnormal phase");
        const auto below = el::expm1(C(-0., -0.));
        check(std::signbit(below.real()) && std::signbit(below.imag()), "complex expm1 signed zeros");
    } else {
        const auto cancel = el::expm1(C(0x1p-61f, 0x1p-30f));
        check(cancel == C(-0x1.555556p-124f, 0x1p-30f), "complex float expm1 cancellation");
    }
    const auto [s,c] = el::sincos<C>(z.span());
    const auto root = el::sqrt<C>(z.span());
    const auto l = el::log<C>(z.span());
    const auto angle = el::angle<C>(z.span());
    for (std::size_t i=0; i<z.size(); ++i) {
        check(s[i] == el::sin(z[i]) && c[i] == el::cos(z[i]), "complex paired sine and cosine");
        check(root[i] == el::sqrt(z[i]), "complex square root scalar and bulk");
        check(l[i] == el::log(z[i]) && l[i].imag() == angle[i], "complex log and angle");
    }
    expect_error<radix::ShapeError>([&] {
        el::sincos_into<C>(z.span(),z.span(),z.span());
    }, "overlapping paired outputs");
    expect_error<radix::ShapeError>([&] {
        el::log_into<C>(z.span().first(272),z.span().last(272));
    }, "overlapping log input and output");
    el::sqrt_into<C>(z.span(),z.span());
    for (std::size_t i=0; i<z.size(); ++i) check(z[i] == root[i], "in-place square root");
    check(el::sqrt(C(-4,-R{})) == C(0,-2), "below the negative real axis");
}

int main() {
    test_complex_functions<float>();
    test_complex_functions<double>();
    test_sqrt<float, std::uint32_t>();
    test_sqrt<double, std::uint64_t>();
    test_functions<float>();
    test_functions<double>();
    test_float_midpoints();
    test_hypot_midpoints();
}
