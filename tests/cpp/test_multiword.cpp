#include "check.hpp"
#include "elementary/refinement/multiword.hpp"
#include <radix/arithmetic/big_int.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>

namespace {
using radix::arithmetic::BigInt;
using N = radix::elementary::detail::Multiword;

// An exact, unbounded base-2^32 number for cross-checking the fixed stack.
BigInt shift(BigInt x, int count) {
    if (!count) return x;
    return BigInt::from_bytes(std::string(4*count, '\0') + x.magnitude_bytes());
}

struct Exact {
    BigInt n;
    int scale;
    Exact(BigInt n, int s) : n(n), scale(s) {}
    Exact(const N& x) : scale(x.scale) {
        for (int i = N::width; i-- > 0;) n = shift(n,1) + x.word[i];
    }
    friend Exact operator*(const Exact& a, const Exact& b) { return {a.n*b.n, a.scale+b.scale}; }
    friend Exact operator+(const Exact& a, const Exact& b) {
        const int s = std::min(a.scale, b.scale);
        return {shift(a.n,a.scale-s) + shift(b.n,b.scale-s), s};
    }
    friend bool operator<=(const Exact& a, const Exact& b) {
        const int s = std::min(a.scale, b.scale);
        return shift(a.n,a.scale-s) <= shift(b.n,b.scale-s);
    }
};
}

int main() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double top = std::numeric_limits<double>::max();
    for (double x : {0., tiny, 3*tiny, 0x1p-1022, 1., 0x1p512, top})
        check(N(x).nearest() == x, "binary64 round trip");
    check(N(1.5).nearest(-1074) == 2*tiny && N(2.5).nearest(-1074) == 2*tiny,
          "ties to even at the bottom of the range");
    check(N::add(N(1.),N(0x1p-53),false).nearest() == 1., "even midpoint");
    const auto below = N::subtract(N(1.),N(0x1p-54),false);
    check(below.nearest() == 1. && N::subtract(below,N(0x1p-120),false).nearest() == 1.-0x1p-53,
          "sticky bit at a binade transition");
    const auto overflow = N::add(N(top),N(0x1p970),false);
    check(std::isinf(overflow.nearest()) &&
          N::subtract(overflow,N(0x1p900),false).nearest() == top, "overflow breakpoint");

    std::mt19937 rng(404);
    const auto random_value = [&]() {
        N x;
        x.scale = static_cast<int>(rng()%21)-10;
        for (auto& w : x.word) w = rng();
        x.word.back() = (x.word.back() >> (rng()%32)) | 1u;
        return x;
    };
    const Exact one(N(1.));
    for (int i = 0; i < 512; ++i) {
        auto a = random_value(), b = random_value();
        if (i%8 == 0) { b = a; b.word[0] ^= 1; }
        if (b < a) std::swap(a,b);
        const Exact x(a), y(b);
        const unsigned d = 1 + rng()%65535;
        check(Exact(N::add(a,b,false)) <= x+y && x+y <= Exact(N::add(a,b,true)), "sum enclosure");
        check(Exact(N::subtract(b,a,false))+x <= y && y <= Exact(N::subtract(b,a,true))+x,
              "difference enclosure");
        check(Exact(N::multiply(a,b,false)) <= x*y && x*y <= Exact(N::multiply(a,b,true)),
              "product enclosure");
        const Exact divisor{N(d)};
        check(Exact(a.divide(d,false))*divisor <= x && x <= Exact(a.divide(d,true))*divisor,
              "small divisor enclosure");
        const N lower = N::reciprocal(a,false), upper = N::reciprocal(a,true);
        check(Exact(lower)*x <= one && one <= Exact(upper)*x, "reciprocal enclosure");
        check(lower.nearest() == upper.nearest(), "reciprocal convergence");
        const auto bits = (std::uint64_t{rng()}<<32 | rng()) & 0x7fefffffffffffffULL;
        const double v = std::bit_cast<double>(bits);
        check(N(v).nearest() == v, "random round trip");
    }
}
