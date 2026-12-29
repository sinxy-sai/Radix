#include "adaptive.hpp"
#include "narrow.hpp"
#include "positive.hpp"
#include "complex_power.hpp"
#include "elementary/scalar/sqrt_kernel.hpp"

#include "arithmetic/dyadic.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace radix::elementary::detail {
namespace {

using arithmetic::BigInt;
using arithmetic::detail::as_uint;
using arithmetic::detail::Dyadic;
using arithmetic::detail::nearest;
using arithmetic::detail::power_of_two;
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

// An exact midpoint is dyadic. Write x = m*2^e with m odd and
// |y| = n/2^q in lowest terms. A dyadic result requires an exact
// 2^q-th root of m and e divisible by 2^q. Its odd part can have
// at most 54 bits, including at the overflow and subnormal boundaries.
template<Real T = double>
std::optional<T> dyadic_power(double x, double y) {
    if (x == 1. || !y) return T{1};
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
    if (m == 1) return std::ldexp(T{1}, e);
    if (n >= 35) return {};
    std::uint64_t odd = 1;
    for (unsigned i = 0; i < n; ++i) {
        if (odd > ((1ULL << 54)-1)/m) return {};
        odd *= m;
    }
    return e < 0 ? nearest<T>(odd, -e) : nearest<T>(power_of_two(e)*odd, 0);
}

class Grid {
protected:
    std::size_t p;
    BigInt unit;
    bool single;

    // Bounds computed once at this scale also enclose every coarser
    // grid after an outward shift. Extra bits cover a binary64 exponent.
    static constexpr std::size_t stored = 1216;
    static Interval coarsen(const Interval& t, std::size_t bits) {
        return {t.lo >> bits, (t.hi >> bits) + 1};
    }
    using Range = Interval;
    static constexpr bool fixed = true;
    Interval ratio(const Interval& a, const Interval& b) const {
        return {(a.lo << p) / b.hi, (a.hi << p) / b.lo + 1};
    }
    bool done(const Interval& term, const Interval&) const { return term.hi <= 4; }
    double approximate(const Interval& a) const { return nearest(a.lo, p); }
    std::pair<Interval, unsigned> binade(const Interval& a) const {
        const auto bits = a.lo.bit_length()-1;
        const auto base = power_of_two(bits);
        return {{base,base}, static_cast<unsigned>(bits-p)};
    }
    template<Real T>
    std::optional<T> rounded(const Interval& a) const {
        if (a.lo.negative()) return {};
        const T lo = nearest<T>(a.lo, p), hi = nearest<T>(a.hi, p);
        if (lo != hi) return {};
        return lo;
    }
    Interval inverse_scale(int k) const {
        if (static_cast<std::size_t>(k) > p) return {0, 1};
        const auto v = power_of_two(p-k);
        return {v, v};
    }
    std::optional<double> round(const Interval& a, int shift, bool negative) const {
        if (a.lo.negative()) return {};
        const auto endpoint = [&](const BigInt& n) {
            const auto converted = [&](const BigInt& a, std::size_t bits) -> double {
                return single ? nearest<float>(a, bits) : nearest<double>(a, bits);
            };
            return shift > 0 ? converted(n << shift, p) : converted(n, p+(-shift));
        };
        const double lo = endpoint(a.lo), hi = endpoint(a.hi);
        if (lo != hi) return {};
        return negative ? -lo : lo;
    }

    Interval product(const Interval& a, const Interval& b) const {
        return {(a.lo*b.lo) >> p, ((a.hi*b.hi) >> p) + 1};
    }

    Interval argument(double x) const {
        const Dyadic a(x);
        if (a.exponent >= 0 || p >= static_cast<std::size_t>(-a.exponent)) {
            const auto shift = a.exponent >= 0 ? p + a.exponent : p - (-a.exponent);
            const auto v = BigInt(a.mantissa) << shift;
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
        return {floor_root(a.lo << p), floor_root(a.hi << p) + 1};
    }

    // Positive term magnitudes. The next term and the omitted tail are
    // bounded geometrically (ratio <= 1/2, including the first cosine term).
    Interval series(Op op, const Interval& x) const {
        const auto z = product(x, x);
        if (op == Op::atan) {
            Interval power = x, sum = x;
            for (std::uint64_t k = 3;; k += 2) {
                power = product(power, z);
                const auto term = power.divide(k);
                if (term.hi <= 4) return {sum.lo-term.hi, sum.hi+term.hi};
                sum = (k & 2) ? sum - term : sum + term;
            }
        }
        Interval term = op == Op::cos ? Interval{unit, unit} : x;
        Interval sum = term;
        for (std::uint64_t k = 1;; k += 2) {
            term = product(term, z);
            if (op == Op::sin) term = term.divide(BigInt(k+1)*(k+2));
            if (op == Op::cos) term = term.divide(BigInt(k)*(k+1));
            if (op == Op::asin) term = term.times(BigInt(k)*k).divide(BigInt(k+1)*(k+2));
            if (term.hi <= 4) return {sum.lo-term.hi*2, sum.hi+term.hi*2};
            sum = (op == Op::asin || (k & 2)) ? sum + term : sum - term;
        }
    }

    Interval half_pi() const {
        if (p > stored) return machin();
        static const Interval value = Grid(stored).machin();
        return coarsen(value, stored-p);
    }

    Interval machin() const {
        // Machin's identity. This pass is independent of the binary64 tables.
        const Interval one{unit, unit};
        return series(Op::atan, one.divide(5)).times(8)
             - series(Op::atan, one.divide(239)).times(2);
    }

    std::optional<Interval> circular(Op op, Interval t) const {
        unsigned q = 0;
        // The series already converges here. Avoid constructing pi for
        // small inputs whose first correction is close to half an ulp.
        if (t.hi*4 > unit*3) {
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

    std::optional<Interval> circular(Op op, double x) const {
        return circular(op, argument(x));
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

    Interval angle(double y, double x, bool increment = false) const {
        const Dyadic a(std::abs(y)), b(std::abs(x));
        int e = std::min(a.exponent, b.exponent);
        if (increment) e = std::min(e, 0);
        auto n = power_of_two(a.exponent-e)*a.mantissa;
        auto d = power_of_two(b.exponent-e)*b.mantissa;
        bool negative = x < 0.;
        if (increment) {
            // Keep 1+x on the exact dyadic grid, even if |x| is tiny.
            const auto one = power_of_two(-e);
            d = negative ? one-d : one+d;
            negative = d.negative();
            if (negative) d = -d;
        }
        const bool swap = n > d;
        if (swap) std::swap(n,d);
        const bool shift = n+n > d;
        const auto numerator = (shift ? d-n : n) << p;
        const auto den = shift ? n+d : d;
        auto v = series(Op::atan, Interval{numerator, numerator}.divide(den));
        if (shift || swap || negative) {
            const auto half = half_pi();
            if (shift) v = half.divide(2) - v;
            if (swap) v = half - v;
            if (negative) v = half.times(2) - v;
        }
        return y < 0 ? -v : v;
    }

public:
    explicit Grid(std::size_t bits, bool binary32 = false)
        : p(bits), unit(power_of_two(bits)), single(binary32) {}

    std::optional<double> evaluate(Op op, double y, double x) const {
        Interval v;
        if (op == Op::atan || op == Op::atan2) {
            v = angle(y, op == Op::atan ? 1. : x);
        } else if (op == Op::sinpi || op == Op::cospi) {
            const auto t = product(half_pi(), argument(2 * std::abs(y)));
            v = series(op == Op::sinpi ? Op::sin : Op::cos, t);
            if (op == Op::sinpi && y < 0) v = -v;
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

// v is a binary32 midpoint obtained by evaluating the function in
// binary64. Reuse the same enclosing series, rounding each endpoint on
// the requested grid. In particular, dyadic powers can be exact ties.
float resolve_midpoint(Op op, double v, double x, double y) noexcept {
    if (op == Op::atan2 && std::abs(v) < 0x1p-126) {
        // The quotient of two binary32 numbers is either exactly this
        // midpoint or farther away than a binary64 ulp: the normalized
        // denominator has at most 24 bits. atan reduces its magnitude
        // by less than r^3/3. At an exact tie always choose toward zero.
        return static_cast<float>(std::bit_cast<double>(std::bit_cast<std::uint64_t>(v) - 1));
    }
    if (op == Op::exp2 && x == -150.) return 0.f;
    if (op == Op::pow) {
        x = std::abs(x);
        if (const auto exact = dyadic_power<float>(x, y)) return std::signbit(v) ? -*exact : *exact;
    }
    for (std::size_t p = 128;; p *= 2) {
        switch (op) {
            case Op::sin: case Op::cos: case Op::tan:
            case Op::asin: case Op::acos: case Op::atan: case Op::atan2:
            case Op::sinpi: case Op::cospi:
                if (const auto r = Grid(p, true).evaluate(op, x, y)) return static_cast<float>(*r);
                break;
            default:
                if (const auto r = Positive<Grid>(p, true).evaluate_positive(op, x, y)) {
                    const auto rounded = static_cast<float>(*r);
                    return op == Op::pow && std::signbit(v) ? -rounded : rounded;
                }
        }
    }
}

template<Real T>
T adaptive_hyperbolic(Op op, double x) noexcept {
    for (std::size_t p = 128;; p *= 2) {
        if (auto v = Positive<Grid>(p).evaluate_hyperbolic<T>(op, x)) return *v;
    }
}

template float adaptive_hyperbolic<float>(Op, double) noexcept;
template double adaptive_hyperbolic<double>(Op, double) noexcept;

double refine_rotation(ComplexOp op, double scale, double phase,
                       bool imag, double estimate, bool single) noexcept {
    // Exact real powers of two (in particular 2^-150) may themselves
    // be ties. The result on that axis is already exact in binary64.
    if (op == ComplexOp::exp2 && phase == 0.) return estimate;
    if (std::abs(scale) > 2200.) return estimate;
    for (std::size_t p = 128; p <= 4096; p *= 2) {
        const auto v = ComplexGrid<Grid>(p, single).rotation(op, scale, phase, imag, std::signbit(estimate));
        if (v) return *v;
    }
    return estimate;
}

double exact_log_component(Op op, double x, double y, bool phase, bool single) noexcept {
    for (std::size_t p = 128;; p *= 2)
        if (auto v = ComplexGrid<Grid>(p, single).log_component(op, x, y, phase)) return *v;
}

std::optional<Complex<double>> wide_complex_power(double x, double y, double a, double b, bool single) noexcept {
    // Algebraic special cases may land on an exact midpoint. The caller
    // retains its symbolic or dyadic result when an interval straddles it.
    // The phase error is multiplied by w. Leave enough fractional
    // bits after that multiplication for the two final roundings.
    const int growth = std::max(0, std::ilogb(std::max(std::abs(a), std::abs(b))));
    const auto first = std::size_t(std::max(128, (growth + (single ? 64 : 96) + 31) & ~31));
    for (std::size_t p = first;; p = std::min<std::size_t>(4096, p*2)) {
        if (auto v = PowerGrid<Grid>(p, single).evaluate(x, y, a, b)) return v;
        if (p == 4096) break;
    }
    return {};
}

double exact_atan_imag(double x, double y) noexcept {
    for (std::size_t p = 128;; p *= 2)
        if (auto v = ComplexGrid<Grid>(p).atan_imag(x, y)) return *v;
}

double exact_expm1_real(double x, double y) noexcept {
    if (std::abs(x) <= 1. && std::abs(y) <= 1.5)
        if (auto v = wide_expm1_real(x, y)) return *v;
    const auto extra = static_cast<std::size_t>(std::max(0, std::ilogb(y)) + 7) / 8 * 8;
    for (std::size_t p = 192;; p *= 2)
        if (auto v = Positive<Grid>(p + extra).evaluate_expm1_real(x, y)) return *v;
}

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
        return {op == Op::cos || op == Op::cospi ? 1. : y, bits};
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
