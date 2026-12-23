#include "adaptive.hpp"
#include "positive.hpp"
#include "sqrt_kernel.hpp"

#include <radix/arithmetic/big_int.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace radix::elementary::detail {
namespace {

using arithmetic::BigInt;
using backend::Op;

// Fixed-point intervals in units of 2^-p. Keep multiplication and
// division on nonnegative operands. Addition and subtraction are exact.
struct Interval {
    BigInt lo, hi;

    Interval operator-() const { return {-hi, -lo}; }
    Interval operator-(const Interval& b) const { return {lo - b.hi, hi - b.lo}; }
    Interval operator+(const Interval& b) const { return {lo + b.lo, hi + b.hi}; }
    Interval times(const BigInt& n) const { return {lo*n, hi*n}; }
    Interval divide(const BigInt& n) const { return {lo/n, hi/n + 1}; }
};

BigInt power_of_two(std::size_t k) {
    std::string bytes(k / 8 + 1, '\0');
    bytes.back() = static_cast<char>(1u << (k % 8));
    return BigInt::from_bytes(bytes);
}

BigInt drop_bytes(const BigInt& x, std::size_t count) {
    const auto s = x.magnitude_bytes();
    return count >= s.size() ? BigInt{} : BigInt::from_bytes(std::string_view(s).substr(count));
}

std::uint64_t as_uint(const BigInt& x) {
    const auto bytes = x.magnitude_bytes();
    std::uint64_t n = 0;
    for (auto i = bytes.size(); i-- > 0;) n = (n << 8) | static_cast<unsigned char>(bytes[i]);
    return n;
}

struct Dyadic {
    int exponent;
    std::uint64_t mantissa;
    explicit Dyadic(double x) {
        mantissa = static_cast<std::uint64_t>(std::ldexp(std::frexp(x, &exponent), 53));
        exponent -= 53;
    }
};

// Round a nonnegative endpoint directly to binary64, including subnormals.
double nearest(const BigInt& x, std::size_t p) {
    if (x.is_zero()) return 0.;
    const auto length = x.bit_length();
    if (length > p + 1024) return std::numeric_limits<double>::infinity();
    const auto bits = std::max(length > 53 ? length-53 : 0, p > 1074 ? p-1074 : 0);
    const auto step = power_of_two(bits);
    auto [q, rem] = x.divmod(step);
    auto n = as_uint(q);
    const auto twice = rem + rem;
    if (twice > step || (twice == step && (n & 1))) ++n;
    const int exponent = bits < p ? -static_cast<int>(p-bits) : static_cast<int>(bits-p);
    return std::ldexp(static_cast<double>(n), exponent);
}

// An exact midpoint is dyadic. Write x = m*2^e with m odd and
// |y| = n/2^q in lowest terms. A dyadic result requires an exact
// 2^q-th root of m and e divisible by 2^q. Its odd part can have
// at most 54 bits, including at the overflow and subnormal boundaries.
std::optional<double> dyadic_power(double x, double y) {
    if (x == 1. || !y) return 1.;
    if (std::abs(y) > 2048) return {};  // interior results only
    Dyadic a(x), b(std::abs(y));
    const int ax = std::countr_zero(a.mantissa), by = std::countr_zero(b.mantissa);
    auto m = a.mantissa >> ax;
    int e = a.exponent + ax;
    const int q = -(b.exponent + by);
    if (q > 10 || (y < 0 && m != 1)) return {};
    for (int i = 0; i < q; ++i) {
        if (e % 2) return {};
        const auto root = static_cast<std::uint64_t>(scalar_sqrt(static_cast<double>(m)));
        if (root*root != m) return {};
        e /= 2;
        m = root;
    }
    const auto n = static_cast<unsigned>((b.mantissa >> by) << std::max(0, -q));
    e *= y < 0 ? -static_cast<int>(n) : static_cast<int>(n);
    if (m == 1) return std::ldexp(1., e);
    if (n >= 35) return {};
    std::uint64_t odd = 1;
    for (unsigned i = 0; i < n; ++i) {
        if (odd > ((1ULL << 54)-1)/m) return {};
        odd *= m;
    }
    return e < 0 ? nearest(odd, -e) : nearest(power_of_two(e)*odd, 0);
}

class Grid {
    std::size_t p;
    BigInt unit;

protected:
    using Range = Interval;
    static constexpr bool fixed = true;
    Interval ratio(const Interval& a, const Interval& b) const {
        return {a.lo*unit/b.hi, a.hi*unit/b.lo + 1};
    }
    bool done(const Interval& term, const Interval&) const { return term.hi <= 4; }
    double approximate(const Interval& a) const { return nearest(a.lo, p); }
    Interval inverse_scale(int k) const {
        if (static_cast<std::size_t>(k) > p) return {0, 1};
        const auto v = power_of_two(p-k);
        return {v, v};
    }
    std::optional<double> round(const Interval& a, int shift, bool negative) const {
        if (a.lo.negative()) return {};
        const auto endpoint = [&](const BigInt& n) {
            return shift > 0 ? nearest(n*power_of_two(shift), p) : nearest(n, p+(-shift));
        };
        const double lo = endpoint(a.lo), hi = endpoint(a.hi);
        if (lo != hi) return {};
        return negative ? -lo : lo;
    }

    Interval product(const Interval& a, const Interval& b) const {
        return {drop_bytes(a.lo*b.lo, p/8), drop_bytes(a.hi*b.hi, p/8) + 1};
    }

    Interval argument(double x) const {
        const Dyadic a(x);
        if (a.exponent >= 0 || p >= static_cast<std::size_t>(-a.exponent)) {
            const auto shift = a.exponent >= 0 ? p + a.exponent : p - (-a.exponent);
            const auto v = power_of_two(shift)*a.mantissa;
            return {v, v};
        }
        const BigInt v(a.mantissa);
        return Interval{v, v}.divide(power_of_two(-a.exponent-p));
    }

    // Integer Newton iteration starts above sqrt(N) and stops at floor(sqrt(N)).
    Interval root(const Interval& a) const {
        const auto floor_root = [](const BigInt& n) {
            if (n.is_zero()) return BigInt{};
            BigInt v = power_of_two((n.bit_length()+1)/2);
            for (;;) {
                auto next = (v + n/v) / 2;
                if (next >= v) return v;
                v = std::move(next);
            }
        };
        return {floor_root(a.lo*unit), floor_root(a.hi*unit) + 1};
    }

    // Positive term magnitudes. The next term and the omitted tail are
    // bounded geometrically (ratio <= 1/2, including the first cosine term).
    Interval series(Op op, const Interval& x) const {
        const auto z = product(x, x);
        Interval term = op == Op::cos ? Interval{unit, unit} : x;
        Interval sum = term;
        for (std::uint64_t k = 1;; k += 2) {
            term = product(term, z);
            if (op == Op::sin) term = term.divide(BigInt(k+1)*(k+2));
            if (op == Op::cos) term = term.divide(BigInt(k)*(k+1));
            if (op == Op::atan) term = term.times(k).divide(k+2);
            if (op == Op::asin) term = term.times(BigInt(k)*k).divide(BigInt(k+1)*(k+2));
            if (term.hi <= 4) return {sum.lo-term.hi*2, sum.hi+term.hi*2};
            sum = (op == Op::asin || (k & 2)) ? sum + term : sum - term;
        }
    }

    Interval half_pi() const {
        // Machin's identity. This pass is independent of the binary64 tables.
        const Interval one{unit, unit};
        return series(Op::atan, one.divide(5)).times(8)
             - series(Op::atan, one.divide(239)).times(2);
    }

    std::optional<Interval> circular(Op op, double x) const {
        auto t = argument(x);
        unsigned q = 0;
        // The series already converges here. Avoid constructing pi for
        // small inputs whose first correction is close to half an ulp.
        if (x > 0.75) {
            const auto half = half_pi();
            const auto n = (t.lo + half.lo/2)/half.lo;
            t = t - half.times(n);
            q = static_cast<unsigned>(as_uint(n % 4));
        }
        if (t.lo <= 0 && t.hi >= 0) return {};
        const bool minus = t.hi < 0;
        if (minus) t = -t;
        if (t.hi > unit) return {};
        const unsigned phase = (q + (op == Op::cos)) & 3u;
        const bool swap = phase & 1u;
        auto v = series(swap ? Op::cos : Op::sin, t);
        if (op == Op::tan) {
            const auto d = series(swap ? Op::sin : Op::cos, t);
            if (v.lo <= 0 || d.lo <= 0) return {};
            const Interval ratio{v.lo*unit/d.hi, v.hi*unit/d.lo + 1};
            return swap != minus ? -ratio : ratio;
        }
        return (phase >= 2) != (minus && !swap) ? -v : v;
    }

    Interval inverse(Op op, double y) const {
        const auto x = argument(std::abs(y));
        const bool big = std::abs(y) > 0.5;
        const auto a = big ? root((Interval{unit,unit} - x).divide(2)) : x;
        auto v = series(Op::asin, a);
        if (big) {
            const auto twice = v.times(2);
            if (op == Op::acos) return y < 0 ? half_pi().times(2)-twice : twice;
            v = half_pi() - twice;
        }
        if (y < 0) v = -v;
        return op == Op::acos ? half_pi()-v : v;
    }

    Interval angle(double y, double x) const {
        const Dyadic a(std::abs(y)), b(std::abs(x));
        const auto e = std::min(a.exponent, b.exponent);
        auto n = power_of_two(a.exponent-e)*a.mantissa;
        auto d = power_of_two(b.exponent-e)*b.mantissa;
        const bool swap = n > d;
        if (swap) std::swap(n,d);
        const bool shift = n+n > d;
        const auto numerator = (shift ? d-n : n)*unit;
        const auto den = shift ? n+d : d;
        auto v = series(Op::atan, Interval{numerator, numerator}.divide(den));
        if (shift || swap || x < 0) {
            const auto half = half_pi();
            if (shift) v = half.divide(2) - v;
            if (swap) v = half - v;
            if (x < 0) v = half.times(2) - v;
        }
        return y < 0 ? -v : v;
    }

public:
    explicit Grid(std::size_t bits) : p(bits), unit(power_of_two(bits)) {}

    std::optional<double> evaluate(Op op, double y, double x) const {
        Interval v;
        if (op == Op::atan || op == Op::atan2) {
            v = angle(y, op == Op::atan ? 1. : x);
        } else if (op == Op::asin || op == Op::acos) {
            v = inverse(op, y);
        } else {
            const auto a = circular(op, std::abs(y));
            if (!a) return {};
            v = y < 0 && op != Op::cos ? -*a : *a;
        }
        if (v.lo.negative() != v.hi.negative()) return {};
        const bool negative = v.lo.negative();
        if (negative) v = -v;
        return round(v, 0, negative);
    }
};

}  // namespace

double exact_positive(Op op, double x, double y) noexcept {
    if (op == Op::pow) {
        if (const auto exact = dyadic_power(x, y)) return *exact;
    }
    if (const auto v = wide_positive(op, x, y)) return *v;
    return adaptive_positive(op, x, y).value;
}

AdaptiveResult adaptive_positive(Op op, double x, double y, std::size_t bits) noexcept {
    if (op == Op::pow) {
        if (const auto exact = dyadic_power(x, y)) return {*exact, 0};
    }
    if (op == Op::exp2 && x == -1075.) return {0., 0};
    // With p >= 128 the reduced log argument and all denominators can
    // be constructed on a nonzero grid, even next to -1 for log1p.
    bits = (std::max<std::size_t>(bits, 128)+7)/8*8;
    for (;;) {
        if (const auto v = Positive<Grid>(bits).evaluate_positive(op, x, y)) return {*v, bits};
        bits *= 2;
    }
}

// Called only for positive ratios <= 2^-56. With a 53-bit denominator,
// a nonzero gap to a midpoint is larger than r^3/3. Only an exact tie
// needs adjustment, and a dyadic ratio can tie only in the bottom binade.
double tiny_ratio(double n, double d) noexcept {
    const double q = n/d;
    if (q == 0. || q > 0x1p-1021) return q;
    const Dyadic a(n), b(d);
    const int k = std::countr_zero(a.mantissa), l = std::countr_zero(b.mantissa);
    if (a.exponent-b.exponent+k-l == -1075) {
        const auto u = a.mantissa >> k, v = b.mantissa >> l;
        if (u % v == 0 && ((u/v) & 3u) == 3u)
            return std::bit_cast<double>(std::bit_cast<std::uint64_t>(q)-1);
    }
    return q;
}

AdaptiveResult adaptive_trig(backend::Op op, double y, double x, std::size_t bits) noexcept {
    if (y == 0 && op != Op::acos && (op != Op::atan2 || x > 0))
        return {op == Op::cos ? 1. : y, bits};
    if (op == Op::acos && y == 1.) return {0., bits};
    // The extra whole bytes keep the absolute error in n*pi/2 small.
    const bool circular = op == Op::sin || op == Op::cos || op == Op::tan;
    const int exponent = circular ? std::max(0, std::ilogb(std::abs(y))) : 0;
    bits = (std::max<std::size_t>(bits, 32) + 7) / 8 * 8;
    for (;;) {
        const auto p = bits + (exponent+7)/8*8;
        if (const auto v = Grid(p).evaluate(op, y, x)) return {*v, bits};
        bits *= 2;
    }
}

}  // namespace radix::elementary::detail
