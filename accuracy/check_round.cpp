// Check ties-away rounding without using a floating-point addition, libm
// or the implementation's own rounding path to generate the expected bits.
#include <radix/arithmetic.hpp>
#include <radix/core/backend.hpp>
#include <radix/core/execution.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <type_traits>

namespace {
using radix::execution::Simd;

template <class T> using Word = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <class T> Word<T> reference(Word<T> bits) {
    using U = Word<T>;
    constexpr int fraction = std::numeric_limits<T>::digits - 1;
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    constexpr U sign = U{1} << (8 * sizeof(T) - 1);
    const int exponent = int((bits & (sign - 1)) >> fraction) - bias;
    if (exponent >= fraction) return bits; // already integral or nonfinite
    if (exponent < -1) return bits & sign;
    if (exponent == -1) return (bits & sign) | (U(bias) << fraction);
    // Bit encodings are ordered by magnitude within either sign. A carry
    // out of the significand also increments the exponent correctly.
    const U unit = U{1} << (fraction - exponent);
    return (bits + (unit >> 1)) & ~(unit - 1);
}

template <class T, class Generate> bool check(std::uint64_t count, Generate generate) {
    constexpr std::size_t block = 4096;
    alignas(64) std::array<T, block> x, y;
    std::array<Word<T>, block> expected;
    for (std::uint64_t first = 0; first < count; first += block) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(block, count - first));
        for (std::size_t i = 0; i < n; ++i) {
            const Word<T> bits = generate(first + i);
            x[i] = std::bit_cast<T>(bits);
            expected[i] = reference<T>(bits);
        }
        for (auto simd : {Simd::automatic, Simd::avx2, Simd::scalar}) {
            radix::execution::ScopedContext scope({1, 0, simd});
            radix::arithmetic::round_into<T>({x.data(), n}, {y.data(), n});
            for (std::size_t i = 0; i < n; ++i) {
                const auto actual = std::bit_cast<Word<T>>(y[i]);
                if (actual == expected[i] || (std::isnan(x[i]) && std::isnan(y[i]))) continue;
                std::cerr << "SIMD limit " << int(simd) << std::hex << ", input "
                          << std::bit_cast<Word<T>>(x[i]) << ", got " << actual << ", expected "
                          << expected[i] << '\n';
                return false;
            }
        }
    }
    std::cout << 8 * sizeof(T) << "-bit round: " << count << " inputs per SIMD limit\n";
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const bool full = argc == 2 && std::string_view(argv[1]) == "--full";
    if (argc > 1 && !full) {
        std::cerr << "usage: radix_check_round [--full]\n";
        return 2;
    }
    std::cout << "CPU backend " << radix::backend::name() << '\n';
    const std::uint64_t stride = full ? 1 : 1009;
    const auto count = ((std::uint64_t{1} << 32) + stride - 1) / stride;
    if (!check<float>(count, [=](auto i) { return static_cast<std::uint32_t>(i * stride); })) return 1;

    // One quarter raw bit patterns. The rest lie on or one representable
    // step away from a half-integer, up to the last such binade.
    std::mt19937_64 rng(230026);
    const auto sample = [&](std::uint64_t i) -> std::uint64_t {
        const auto bits = rng();
        if (i % 4 == 0) return bits;
        const auto integer = bits & ((std::uint64_t{1} << (i % 53)) - 1);
        const double tie = static_cast<double>(integer) + .5;
        return std::bit_cast<std::uint64_t>(i & 4 ? -tie : tie) + (i % 4) - 2;
    };
    return check<double>(full ? 1u << 25 : 1u << 18, sample) ? 0 : 1;
}
