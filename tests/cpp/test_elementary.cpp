#include <radix/elementary.hpp>
#include "check.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <random>

template<radix::Real T, class UInt>
void test_sqrt() {
    using Limits = std::numeric_limits<T>;
    namespace el = radix::elementary;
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
        if (std::isfinite(x)) check(el::sqrt(x) == std::sqrt(x), "sqrt random bits");
    }
}

int main() {
    test_sqrt<float, std::uint32_t>();
    test_sqrt<double, std::uint64_t>();
}
