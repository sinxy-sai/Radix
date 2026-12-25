#include <radix/arithmetic.hpp>
#include "check.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace ar = radix::arithmetic;

template<radix::Real T>
bool identical(T x, T y) {
    return (std::isnan(x) && std::isnan(y)) || (x == y && std::signbit(x) == std::signbit(y));
}

template<radix::Real T, class UInt>
void run() {
    using L = std::numeric_limits<T>;
    const T a[] = {-3, -T{0}, 3, 7};
    const T b[] = {2};
    const T c[] = {1, 2};
    const auto product = ar::multiply<T>(a, b);
    check(product[3] == 14 && radix::memory::is_aligned(product.data()), "aligned product");
    check(ar::subtract<T>(b, a)[0] == 5 && ar::add<T>(a, a)[2] == 6, "elementwise arithmetic");
    check(ar::divide<T>(a, b)[0] == -1.5 && ar::divide<T>({}, b).empty(), "division and empty");
    expect_error<radix::ShapeError>([&] { (void)ar::add<T>(a, c); }, "array length mismatch");
    check(identical(ar::divide(T{1}, -T{0}), -L::infinity()), "negative zero divisor");
    check(std::isnan(ar::divide(T{0}, T{0})), "zero divided by zero");
    check(identical(ar::abs(-T{0}), T{0}), "absolute zero");
    check(identical(ar::fmod(T{-4}, T{2}), -T{0}), "signed remainder");
    check(ar::round(T{-0.5}) == -1 && ar::round(T{0.5}) == 1, "ties away");
    check(ar::round(std::nextafter(T{0.5}, T{0})) == 0, "below half");
    check(ar::fmod(L::max(), L::denorm_min()) == 0, "extreme exponent difference");
    check(identical(ar::fmod(-T{0}, T{3}), -T{0}), "zero dividend");
    check(identical(ar::fmod(T{-1}, L::infinity()), T{-1}), "infinite divisor");
    check(std::isnan(ar::fmod(L::infinity(), T{1})), "infinite dividend");
    check(std::isnan(ar::fmod(T{1}, -T{0})), "negative zero divisor");
    // The rounded quotient can land on the next integer. The remainder
    // must still have the dividend's sign, including at an exact multiple.
    for (T d : {T(0.1), T{1}/3, T{3}, T{5} * L::denorm_min(), std::ldexp(T{1}, L::max_exponent - 6)}) {
        for (T k : {T{1}, T{3}, T{5}, T{31}}) {
            const T m = k * d;
            for (T x : {std::nextafter(m, T{0}), m, std::nextafter(m, L::infinity())}) {
                const T r = std::fmod(x, d);
                check(identical(ar::fmod(x, -d), r), "remainder near multiple");
                check(identical(ar::fmod(-x, d), -r), "negative remainder near multiple");
            }
        }
    }

    check(identical(ar::round(-T{0}), -T{0}), "round negative zero");
    check(identical(ar::round(-L::infinity()), -L::infinity()), "round infinity");
    check(std::isnan(ar::round(L::quiet_NaN())), "round nan");
    for (int i = 0; i < L::digits; ++i) {
        // Use the two exact integers. MinGW round can round the predecessor
        // of 0.5 to 1 when its intermediate addition rounds up.
        const T upper = std::ldexp(T{1}, i);
        const T tie = upper - T{0.5};
        for (T v : {std::nextafter(tie, T{0}), tie, std::nextafter(tie, L::infinity())}) {
            const T expected = v < tie ? upper - T{1} : upper;
            check(identical(ar::round(v), expected), "round near positive tie");
            check(identical(ar::round(-v), -expected), "round near negative tie");
        }
    }

    T storage[73]{};
    for (int i = 1; i <= 72; ++i) storage[i] = T(i) / 8;
    for (std::size_t n = 1; n <= 72; ++n) {
        const radix::VectorView<T> v(storage + 1, n);
        const auto left = ar::subtract<T>(b, v);
        const auto right = ar::divide<T>(v, b);
        const auto both = ar::multiply<T>(v, v);
        const auto rounded = ar::floor<T>(v);
        for (std::size_t i = 0; i < n; ++i) {
            check(identical(left[i], b[0] - v[i]), "broadcast left");
            check(identical(right[i], v[i] / b[0]), "broadcast right");
            check(identical(both[i], v[i] * v[i]), "array operands");
            check(identical(rounded[i], std::floor(v[i])), "unaligned unary");
        }
    }

    std::mt19937_64 rng(2026);
    for (int i = 0; i < 5000; ++i) {
        const T x = std::bit_cast<T>(static_cast<UInt>(rng()));
        const T y = std::bit_cast<T>(static_cast<UInt>(rng()));
        if (!std::isfinite(x) || !std::isfinite(y)) continue;
        check(identical(ar::floor(x), std::floor(x)), "floor");
        check(identical(ar::ceil(x), std::ceil(x)), "ceil");
        check(identical(ar::trunc(x), std::trunc(x)), "trunc");
        check(identical(ar::round(x), std::round(x)), "round");
        if (y != 0) check(identical(ar::fmod(x, y), std::fmod(x, y)), "fmod");
    }
}

int main() {
    run<float, std::uint32_t>();
    run<double, std::uint64_t>();
}
