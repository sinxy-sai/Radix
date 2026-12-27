// Differential scan of the public binary32 unary entry points. Emit only
// disagreements and values near narrowing midpoints to the MPFR verifier.
#include <radix/core/execution.hpp>
#include <radix/elementary.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <string_view>
#include <vector>

namespace {
namespace el = radix::elementary;
using Word = std::uint32_t;
constexpr Word sign = 0x80000000u;
constexpr Word finite = 0x7f800000u;
constexpr Word one = 0x3f800000u;

struct Domain {
    Word begin, end, negative;
    std::uint64_t size() const { return std::uint64_t(end - begin) + negative; }
    Word word(std::uint64_t i) const {
        const auto n = end - begin;
        return i < n ? begin + Word(i) : sign | Word(i - n);
    }
};

constexpr Domain all{0, finite, finite};
constexpr Domain positive{0, finite, 1}; // includes -0 at an axis or pole
constexpr Domain unit{0, one + 1, one + 1};
constexpr Domain shifted{0, finite, one + 1};
constexpr Domain above_one{one, finite, 0};

struct Function {
    std::string_view name;
    Domain domain;
    float (*scalar)(float);
    void (*batch)(radix::VectorView<float>, std::span<float>);
    double (*screen)(double);
};

template <bool Cos> double turn(double x) {
    const double a = std::abs(x);
    if (a >= 0x1p24) return Cos ? 1. : std::copysign(0., x);
    const auto n = std::nearbyint(a);
    const auto t = a - n;
    if (!t) return Cos ? (int(n) & 1 ? -1. : 1.) : std::copysign(0., x);
    if (Cos && std::abs(t) == .5) return 0.;
    const auto d = Cos ? .5 - std::abs(t) : t;
    const auto v = std::sin(std::numbers::pi * d);
    return bool(int(n) & 1) != (!Cos && std::signbit(x)) ? -v : v;
}

#define RADIX_SCAN(name, range) {#name, range, el::name<float>, el::name##_into<float>, std::name}
const Function functions[]{
    RADIX_SCAN(sqrt, positive),
    RADIX_SCAN(cbrt, all),
    RADIX_SCAN(exp, all),
    RADIX_SCAN(exp2, all),
    RADIX_SCAN(expm1, all),
    RADIX_SCAN(log, positive),
    RADIX_SCAN(log2, positive),
    RADIX_SCAN(log10, positive),
    RADIX_SCAN(log1p, shifted),
    RADIX_SCAN(sin, all),
    RADIX_SCAN(cos, all),
    RADIX_SCAN(tan, all),
    RADIX_SCAN(asin, unit),
    RADIX_SCAN(acos, unit),
    RADIX_SCAN(atan, all),
    RADIX_SCAN(sinh, all),
    RADIX_SCAN(cosh, all),
    RADIX_SCAN(tanh, all),
    RADIX_SCAN(asinh, all),
    RADIX_SCAN(acosh, above_one),
    RADIX_SCAN(atanh, unit),
    {"sinpi", all, el::sinpi<float>, el::sinpi_into<float>, turn<false>},
    {"cospi", all, el::cospi<float>, el::cospi_into<float>, turn<true>},
};
#undef RADIX_SCAN

// 64 binary64 spacings on either side, including the transition to
// infinity. Subnormal midpoints are odd multiples of 2^-150.
bool near_break(double y) {
    const auto a = std::abs(y);
    if (!(a < 0x1p128 && a >= 0x1p-151)) return false;
    if (a >= 0x1p-126) {
        const auto bits = std::bit_cast<std::uint64_t>(a);
        return ((bits - 0x10000000 + 64) & 0x1fffffff) <= 128;
    }
    const auto u = a * 0x1p150;
    return std::abs(u - (static_cast<Word>(u) | 1)) <= 0x1p-22;
}

struct Probe {
    Word input, scalar, array, screen;
};

struct alignas(64) Report {
    std::uint64_t seen{}, count{};
    std::vector<Probe> candidates;
};

int scan(const Function& f, Word stride) {
    constexpr std::size_t block = 4096;
    constexpr std::size_t cap = 32768;
    const std::uint64_t count = (f.domain.size() + stride - 1) / stride;
    const auto jobs = radix::execution::thread_limit();
    std::vector<Report> parts(jobs);
    radix::execution::parallel_for(jobs, jobs, [&](std::size_t job) {
        auto& report = parts[job];
        alignas(64) std::array<float, block> x, y;
        for (std::uint64_t base = job * block; base < count; base += jobs * block) {
            const auto n = std::min<std::uint64_t>(block, count - base);
            for (std::size_t j = 0; j < n; ++j)
                x[j] = std::bit_cast<float>(f.domain.word((base + j) * stride));
            f.batch({x.data(), std::size_t(n)}, {y.data(), std::size_t(n)});
            for (std::size_t j = 0; j < n; ++j) {
                const double d = f.screen(x[j]);
                const auto s = std::bit_cast<Word>(f.scalar(x[j]));
                const auto a = std::bit_cast<Word>(y[j]);
                const auto ref = std::bit_cast<Word>(static_cast<float>(d));
                if (s == ref && a == ref && !near_break(d)) continue;
                ++report.count;
                if (report.candidates.size() < cap)
                    report.candidates.push_back({std::bit_cast<Word>(x[j]), s, a, ref});
            }
            report.seen += n;
        }
    });
    std::uint64_t seen = 0, probes = 0;
    for (const auto& part : parts) {
        seen += part.seen;
        probes += part.count;
    }
    if (seen != count || probes > cap) {
        std::cerr << f.name << " checked " << seen << '/' << count << ", flagged " << probes << '\n';
        return 1;
    }
    std::cout << seen << ' ' << probes << '\n' << std::hex;
    for (const auto& part : parts) {
        for (const auto& p : part.candidates)
            std::cout << p.input << ' ' << p.scalar << ' ' << p.array << ' ' << p.screen << '\n';
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Word stride{};
    const std::string_view s(argv[2]);
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), stride);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || stride == 0) return 2;
    for (const auto& f : functions)
        if (f.name == argv[1]) return scan(f, stride);
    return 2;
}
