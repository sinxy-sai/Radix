#include "adaptive.hpp"
#include "multiword.hpp"
#include "positive.hpp"
#include "elementary/scalar/sqrt_kernel.hpp"
#include "elementary/kernels/trig_kernel.hpp"

namespace radix::elementary::detail {
namespace {

using backend::Op;
using N = Multiword;

struct Range {
    N lo, hi;

    Range operator+(const Range& b) const noexcept {
        return {N::add(lo, b.lo, false), N::add(hi, b.hi, true)};
    }
    // Only used for nonnegative differences. Clip an uncertain lower
    // endpoint to zero, for example in the reduction of log1p.
    Range operator-(const Range& b) const noexcept {
        return {lo < b.hi ? N{} : N::subtract(lo, b.hi, false), N::subtract(hi, b.lo, true)};
    }
    Range times(unsigned k) const noexcept {
        const N n(k);
        return {N::multiply(lo, n, false), N::multiply(hi, n, true)};
    }
    Range divide(unsigned k) const noexcept {
        return {lo.divide(k, false), hi.divide(k, true)};
    }
};

// Integer floors of the constants on their respective grids. See
// accuracy/bounds.py for independent directed MPFR enclosures.
constexpr N pi_half{{0x52049c11, 0x01b839a2, 0x898cc517, 0x42d18469, 0x921fb544, 1}, -5};
constexpr N log2_value{{0x7298b62d, 0x40f34326, 0x03f2f6af, 0xc9e3b398, 0xd1cf79ab, 0xb17217f7}, -6};
constexpr N log10_value{{0x8a3fb3e7, 0x0b4c28a3, 0xa95b58ae, 0xaaa2b05b, 0x4d763776, 2}, -5};

Range enclose(N n) noexcept {
    auto upper = n;
    upper.increment();
    return {n, upper};
}

struct WideGrid {
    using Range = detail::Range;
    static constexpr bool fixed = false;
    static Range log_two() noexcept { return enclose(log2_value); }
    static Range log_ten() noexcept { return enclose(log10_value); }
    static Range argument(double x) noexcept { const N n(x); return {n,n}; }
    static Range inverse_scale(int k) noexcept { return argument(std::ldexp(1., -k)); }
    static double approximate(const Range& a) noexcept { return a.lo.nearest(); }
    static Range product(const Range& a, const Range& b) noexcept {
        return {N::multiply(a.lo, b.lo, false), N::multiply(a.hi, b.hi, true)};
    }
    static Range ratio(const Range& a, const Range& b) noexcept {
        return product(a, {N::reciprocal(b.hi, false), N::reciprocal(b.lo, true)});
    }
    static bool done(const Range& term, const Range& sum) noexcept {
        return term.hi.zero() || term.hi.scale < sum.hi.scale-5;
    }
    static std::optional<double> round(const Range& a, int shift, bool negative) noexcept {
        const double lo = a.lo.nearest(shift), hi = a.hi.nearest(shift);
        if (lo != hi) return {};
        return negative ? -lo : lo;
    }

    // Absolute term ratio <= 1/2 for the reduced ranges. Keep the
    // alternating corrections separate until their sign is known.
    static Range series(Op op, const Range& x) noexcept {
        const auto z = product(x,x);
        auto term = op == Op::cos ? argument(1.) : x;
        auto sum = term;
        for (unsigned k = 1;; k += 2) {
            term = product(term, z);
            if (op == Op::sin) term = term.divide((k+1)*(k+2));
            if (op == Op::cos) term = term.divide(k*(k+1));
            if (op == Op::atan) term = term.times(k).divide(k+2);
            if (op == Op::asin) term = term.times(k*k).divide((k+1)*(k+2));
            if (done(term, sum)) {
                const auto tail = term.times(2);
                return {(sum-tail).lo, (sum+tail).hi};
            }
            sum = (op == Op::asin || (k & 2)) ? sum + term : sum - term;
        }
    }

    static Range root(double x) noexcept {
        const auto t = argument(x);
        auto upper = argument(scalar_sqrt(x));
        // (u + x/u)/2 >= sqrt(x) for every positive u.
        for (int i = 0; i < 2; ++i) {
            const auto next = (upper + ratio(t,upper)).divide(2);
            upper = {next.hi, next.hi};
        }
        return {ratio(t,upper).lo, upper.hi};
    }

    static std::optional<double> trig(Op op, double y, double x) noexcept {
        const auto half = enclose(pi_half);
        const double a = std::abs(y);
        if (op == Op::sinpi || op == Op::cospi) {
            const auto t = product(half, argument(2 * a));
            return round(series(op == Op::sinpi ? Op::sin : Op::cos, t), 0, op == Op::sinpi && y < 0);
        }
        if (op == Op::atan || op == Op::atan2) {
            const double b = op == Op::atan ? 1. : std::abs(x);
            const bool swap = a > b;
            const auto n = argument(std::min(a,b)), d = argument(std::max(a,b));
            const bool shift = d.hi < (n+n).lo;
            const auto t = shift ? ratio(d-n, d+n)
                                 : (std::max(a,b) == 1. ? n : ratio(n,d));
            auto v = series(Op::atan, t);
            if (shift) v = half.divide(2) - v;
            if (swap) v = half - v;
            if (op == Op::atan2 && x < 0) v = half.times(2) - v;
            return round(v, 0, y < 0);
        }
        if (op == Op::asin || op == Op::acos) {
            const bool big = a > .5;
            auto v = series(Op::asin, big ? root((1.-a)*.5) : argument(a));
            if (big) {
                const auto twice = v.times(2);
                if (op == Op::acos) return round(y < 0 ? half.times(2)-twice : twice, 0, false);
                v = half - twice;
            }
            if (op == Op::acos) return round(y < 0 ? half+v : half-v, 0, false);
            return round(v, 0, y < 0);
        }
        // Long reductions require extra pi bits. Use the expandable
        // grid if the remainder cannot be enclosed on this grid.
        if (a >= 0x1p52) return {};
        auto t = argument(a);
        unsigned q = 0;
        bool minus = false;
        if (a > .75) {
            const auto n = static_cast<std::uint64_t>(a * backend::math::two_over_pi + .5);
            const auto h = product(argument(static_cast<double>(n)), half);
            q = static_cast<unsigned>(n & 3);
            if (t.hi < h.lo) { minus = true; t = h-t; }
            else if (h.hi < t.lo) t = t-h;
            else return {};
            if (t.lo.zero() || argument(1.).hi < t.hi) return {};
        }
        const auto phase = (q + (op == Op::cos)) & 3u;
        const bool swap = phase & 1u;
        auto v = series(swap ? Op::cos : Op::sin, t);
        bool negative = (phase >= 2) != (minus && !swap);
        if (op == Op::tan) {
            const auto d = series(swap ? Op::sin : Op::cos, t);
            if (d.lo.zero()) return {};
            v = ratio(v,d);
            negative = swap != minus;
        }
        return round(v, 0, negative != (y < 0 && op != Op::cos));
    }
};

}  // namespace

std::optional<double> wide_trig(Op op, double y, double x) noexcept {
    return WideGrid::trig(op, y, x);
}

std::optional<double> wide_expm1_real(double x, double y) noexcept {
    // Evaluate the two small terms before subtracting. The whole-word
    // exponent also keeps the square of a subnormal argument representable.
    const auto half = WideGrid::argument(std::abs(y)).divide(2);
    const auto s = WideGrid::series(Op::sin, half);
    const auto d = WideGrid::product(s, s).times(2);
    const auto e = Positive<WideGrid>{}.exp_series(WideGrid::argument(std::abs(x)));
    if (x < 0.) return WideGrid::round(WideGrid::ratio(e + d, WideGrid::argument(1.) + e), 0, true);
    const auto correction = d + WideGrid::product(e, d);
    if (e.hi < correction.lo) return WideGrid::round(correction - e, 0, true);
    if (correction.hi < e.lo) return WideGrid::round(e - correction, 0, false);
    return {};
}

std::optional<double> wide_positive(Op op, double x, double y) noexcept {
    return Positive<WideGrid>{}.evaluate_positive(op, x, y);
}

}  // namespace radix::elementary::detail
