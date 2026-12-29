#include "arithmetic/dyadic.hpp"
#include "core/numeric/exact.hpp"
#include "check.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <random>

namespace {
using radix::arithmetic::BigInt;
using namespace radix::arithmetic::detail;

// Independent reference used by the original arbitrary-precision replay.
template <radix::Real T> struct Reference {
    static constexpr int scale = 2 * (std::numeric_limits<T>::digits - std::numeric_limits<T>::min_exponent);
    BigInt total;

    void repeat(T x, T y, std::size_t count) {
        if (x == 0 || y == 0 || !count) return;
        const Dyadic a(std::abs(x)), b(std::abs(y));
        const int u = std::countr_zero(a.mantissa), v = std::countr_zero(b.mantissa);
        const int shift = scale + a.exponent + b.exponent + u + v;
        const auto term = BigInt(a.mantissa >> u) * (b.mantissa >> v) * count * power_of_two(shift);
        total = std::signbit(x) == std::signbit(y) ? total + term : total - term;
    }

    T rounded() const { return total.negative() ? -nearest<T>(-total, scale) : nearest<T>(total, scale); }
};

template <radix::Real T> void run() {
    using Sum = radix::numeric::ExactSum<T>;
    using Limits = std::numeric_limits<T>;
    using UInt = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    std::mt19937_64 rng(362097);
    auto random = [&] {
        T result;
        do result = std::bit_cast<T>(static_cast<UInt>(rng()));
        while (!std::isfinite(result));
        return result;
    };
    auto compare = [&](const Sum& sum, const Reference<T>& ref) {
        check(std::bit_cast<UInt>(sum.rounded()) == std::bit_cast<UInt>(ref.rounded()),
              "exact product replay");
        check(sum.finite_sign() == (ref.total.is_zero()    ? 0
                                    : ref.total.negative() ? -1
                                                           : 1),
              "exact sign before final rounding");
    };
    constexpr T tiny = Limits::denorm_min(), largest = Limits::max();
    constexpr auto count = std::numeric_limits<std::size_t>::max();
    for (auto x : {tiny, -tiny, Limits::min(), T{1}, largest}) {
        for (auto y : {tiny, T{.5}, T{-1}, largest}) {
            Sum sum;
            Reference<T> ref;
            sum.repeat(x, y, count);
            ref.repeat(x, y, count);
            compare(sum, ref);
        }
    }
    const auto pair = [](T a,T b,T c,T d) {
        Sum reference;
        reference.product(a,b);
        reference.product(c,d);
        const auto actual=radix::numeric::rounded_pair(a,b,c,d);
        check(std::bit_cast<UInt>(actual) == std::bit_cast<UInt>(reference.rounded()),
              "two-product window matches exact accumulation");
    };
    for (unsigned trial = 0; trial < 8192; ++trial) {
        const auto a=random(), b=random(), c=random(), d=random();
        if (!a || !b) continue;
        pair(a,b,c,d);
        pair(a,b,-b,a);
        pair(a,b,-std::nextafter(a,T{}),b);
        if (c && d) {
            Sum denominator, numerator;
            denominator.product(c,c);
            denominator.product(d,d);
            numerator.product(a,c);
            numerator.product(b,d);
            const auto quotient=radix::numeric::rounded_division(radix::Complex<T>(a,b),radix::Complex<T>(c,d));
            check(std::bit_cast<UInt>(quotient.real()) == std::bit_cast<UInt>(numerator.divided_by(denominator)),
                  "two-product quotient matches exact accumulation");
        }
    }
    for (unsigned trial = 0; trial < 1536; ++trial) {
        Sum sum;
        Reference<T> ref;
        auto add = [&](T x, T y, std::size_t n) {
            sum.repeat(x, y, n);
            ref.repeat(x, y, n);
        };
        const auto a = random(), b = random();
        const std::size_t n = rng() % 8192;
        add(a, b, n);
        for (unsigned i = 0; i < trial % 13; ++i) add(random(), random(), 1);
        compare(sum, ref);
        add(-a, b, n);
        compare(sum, ref);
    }
    for (int exponent = Limits::min_exponent - 1; exponent < Limits::max_exponent; ++exponent) {
        const T start = std::ldexp(T{1}, exponent);
        const T step = std::nextafter(start, largest);
        pair(step,T{1.5},tiny,tiny);
        pair(step,T{1.5},tiny,-tiny);
        for (auto sign : {T{-1}, T{0}, T{1}}) {
            Sum sum;
            Reference<T> ref;
            for (auto [x, y] : {std::pair{largest, largest}, std::pair{start, T{1}},
                                std::pair{start, Limits::epsilon() / 2}, std::pair{sign * tiny, tiny},
                                std::pair{-largest, largest}}) {
                sum.product(x, y);
                ref.repeat(x, y, 1);
            }
            compare(sum, ref);
        }
    }
    Sum special;
    special.product(largest, largest);
    special.product(-Limits::infinity(), T{1});
    check(special.rounded() == -Limits::infinity(), "infinity dominates finite terms");
    special.product(Limits::infinity(), T{1});
    check(std::isnan(special.rounded()), "opposite infinities");
    Sum invalid;
    invalid.product(Limits::infinity(), T{0});
    check(std::isnan(invalid.rounded()), "zero times infinity");
    for (auto x : {T{}, tiny, Limits::min(), T{1}, largest, Limits::infinity()}) {
        Sum sum;
        sum.product(x, x);
        check(sum.root() == x, "exact square root of a single term");
    }
    for (int e = Limits::min_exponent + 1; e < Limits::max_exponent; ++e) {
        const T x = std::ldexp(T{1}, e);
        const T gap = x * Limits::epsilon();
        for (int odd = 0; odd <= 1; ++odd) {
            const T a = x + odd * gap;
            Sum sum;
            sum.product(a, a);
            sum.product(a, gap);
            check(sum.root() == a, "just below a square root midpoint");
            sum.product(gap / 2, gap / 2);
            check(sum.root() == a + odd * gap, "ties to even at a square root midpoint");
            sum.product(tiny, tiny);
            check(sum.root() == a + gap, "just above a square root midpoint");
        }
    }
    Sum multiple;
    multiple.repeat(tiny, tiny, 2);
    check(multiple.root() == tiny, "round sqrt(2) down on the subnormal grid");
    multiple.product(tiny, tiny);
    check(multiple.root() == 2 * tiny, "round sqrt(3) up on the subnormal grid");
    Sum overflow;
    overflow.repeat(largest, largest, count);
    check(overflow.root() == Limits::infinity(), "overflowing sum of squares");
    int exponent;
    check(std::isfinite(overflow.normalized(exponent)) && exponent > Limits::max_exponent,
          "normalized overflowing product sum");
    for (T sign : {T{-1}, T{1}}) {
        constexpr T eps = Limits::epsilon();
        T tail{};
        Sum boundary;
        boundary.product(sign, T{1});
        boundary.product(-sign, eps / 4);
        check(boundary.normalized(exponent, &tail) == sign * T{.5} && exponent == 1 &&
                  tail == -sign * eps / 8, "carry into the next binade preserves the low word");
        Sum square;
        square.product(sign * largest, largest);
        check(square.normalized(exponent, &tail) == sign * (1 - eps) &&
                  exponent == 2 * Limits::max_exponent && tail == sign * eps * eps / 4,
              "low word of a product above the largest exponent");
        Sum small;
        small.product(sign * tiny, tiny);
        check(small.normalized(exponent, &tail) == sign * T{.5} && tail == 0,
              "no stale low word below the smallest exponent");
    }
    Sum underflow;
    underflow.product(-tiny, tiny);
    check(underflow.normalized(exponent) == T{-0.5} &&
              exponent == 2 * (Limits::min_exponent - Limits::digits) + 1,
          "normalized smallest negative product");
    Sum divisor;
    divisor.repeat(largest, T{1}, count);
    check(overflow.divided_by(divisor) == largest, "ratio of two overflowing products");
    for (unsigned trial = 0; trial < 8192; ++trial) {
        const T x = random(), y = std::abs(random());
        const T scale = std::abs(random());
        if (!y || !scale || !x) continue;
        Sum num, den;
        num.product(x, scale);
        den.product(y, scale);
        int xe, se;
        const auto xs = std::frexp(x, &xe);
        const auto ss = std::frexp(scale, &se);
        const T mantissa = num.normalized(exponent);
        check(std::abs(mantissa) >= T{0.5} && std::abs(mantissa) < T{1} &&
                  std::scalbn(mantissa, exponent - xe - se) == xs * ss,
              "normalized exact product");
        const auto value = num.divided_by(den);
        check(value == x / y && std::signbit(value) == std::signbit(x), "unrounded product ratio");
    }
    for (int e = Limits::min_exponent - Limits::digits; e < Limits::max_exponent; ++e) {
        const T x = std::ldexp(T{1}, e);
        const T gap = std::max(tiny, x * Limits::epsilon());
        Sum den;
        den.product(T{3}, T{2});
        for (int odd = 0; odd <= 1; ++odd) {
            const T a = x + odd * gap;
            Sum num;
            num.product(a, T{6});
            num.product(gap, T{3});
            num.product(-tiny, tiny);
            check(num.divided_by(den) == a, "below a division midpoint");
            num.product(tiny, tiny);
            check(num.divided_by(den) == (std::fmod(a, 2 * gap) == T{} ? a : a + gap),
                  "ties to even at a division midpoint");
            // A change far below the leading word of the divisor
            // must still settle the direction at a numerator tie.
            auto larger = den, smaller = den;
            larger.product(tiny, tiny);
            smaller.product(-tiny, tiny);
            check(num.divided_by(larger) == a && num.divided_by(smaller) == a + gap,
                  "trailing divisor bits settle a midpoint");
            num.product(tiny, tiny);
            check(num.divided_by(den) == a + gap, "above a division midpoint");
        }
    }
    Sum upper, one;
    upper.product(largest, T{1});
    upper.product(std::ldexp(T{1}, Limits::max_exponent - Limits::digits), T{.5});
    one.product(T{1}, T{1});
    check(upper.divided_by(one) == Limits::infinity(), "quotient at the overflow midpoint");
    one.product(tiny, tiny);
    check(upper.divided_by(one) == largest, "quotient below the overflow midpoint");
    Sum small, two;
    small.product(-tiny, T{1});
    two.product(T{2}, T{1});
    const T zero = small.divided_by(two);
    check(zero == T{} && std::signbit(zero), "negative half subnormal");
    small.product(-tiny, tiny);
    check(small.divided_by(two) == -tiny, "negative tiny quotient");
}
} // namespace

void test_pair_root() {
    using Sum = radix::numeric::ExactSum<double>;
    const auto compare = [](double a, double b) {
        Sum sum;
        sum.product(a, a);
        sum.product(b, b);
        check(radix::numeric::exact_hypot(-a, b) == sum.root(), "two-square integer root");
    };
    std::mt19937_64 rng(53017);
    for (unsigned exponent = 0; exponent < 2047; ++exponent) {
        const auto value = [&](unsigned e) {
            return std::bit_cast<double>((std::uint64_t{e} << 52) | (rng() >> 12));
        };
        for (unsigned gap = 0; gap <= 30; ++gap) {
            const auto a = value(exponent), b = value(exponent > gap ? exponent - gap : 0);
            compare(a, b);
            compare(b, a);
        }
        const auto x = std::bit_cast<double>(std::uint64_t{exponent} << 52);
        compare(x, 0.);
        compare(x, x);
        compare(x, std::nextafter(x, 0.));
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(radix::numeric::exact_hypot(nan, -inf) == inf, "infinite leg wins");
    check(std::isnan(radix::numeric::exact_hypot(-1., nan)), "NaN leg");
}

int main() {
    test_pair_root();
    run<float>();
    run<double>();
}
