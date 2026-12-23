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
