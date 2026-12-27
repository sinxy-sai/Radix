#include "check.hpp"
#include "elementary/refinement/adaptive.hpp"
#include "elementary/refinement/angle_window.hpp"
#include "elementary/refinement/origin.hpp"
#include "elementary/refinement/narrow.hpp"
#include <radix/elementary.hpp>

#include <cmath>
#include <limits>

namespace {
void check_origin() {
    using radix::elementary::detail::origin::rounded;
    // Neighbor spacings on opposite sides of 1 differ by a factor of two.
    double result{};
    for (const auto half : {0x1p-53, -0x1p-54}) {
        check(!rounded(1., {half, 0}, result), "unresolved origin midpoint");
        const auto delta = std::copysign(0x1p-110, half);
        check(rounded(1., {half, -delta}, result) && result == 1., "origin near side");
        check(rounded(1., {half, delta}, result) && result == 1. + 2*half, "origin far side");
    }
}

void check_windows() {
    using radix::elementary::detail::table_fraction;
    // 1600-bit MPFR: round x*512/pi (x*1024/pi for tan) to get the index.
    // Truncate the signed residual at 104 (103) bits and split off 52 low bits.
    struct Case {
        double x;
        unsigned grid;
        std::int64_t high;
        unsigned half_grid;
        std::int64_t half_high;
        std::uint64_t low;
    };
    constexpr Case cases[] {
        {0x1p20, 55, -0x1b1bbead603d9, 110, -0x1b1bbead603d9, 0x57d1f534ddc0d},
        {0x1.fffffffffffffp23, 878, 0x4e441012300be, 733, -0x31bbefedcff42, 0x55fd48b8ddfa0},
        {0x1p24, 878, 0x4e441529fc275, 733, -0x31bbead603d8b, 0x7d1f534ddc0db},
        {0x1.3c083126e978dp127, 222, -0x76fce627a6f60, 443, 0x90319d8590a0, 0xa44ed59fd968a},
        {0x1.9e353f7ced917p512, 94, -0x60a46cbf62155, 187, 0x1f5b93409deab, 0x948e77947cf1e},
        {0x1p1023, 415, -0x7c63043ad6b69, 829, 0x39cfbc529497, 0x535fdafd88fc6},
        {0x1.fffffffffffffp1023, 511, 0x30fa985ac6b90, 1022, 0x30fa985ac6b90, 0x2322ba35e8af6},
    };
    for (const auto& c : cases) {
        const auto full = table_fraction(c.x), half = table_fraction<true>(c.x);
        check(full.index == c.grid && full.fraction.hi == double(c.high)*0x1p-52 &&
              full.fraction.lo == double(c.low)*0x1p-104, "pi/512 window");
        check(half.index == c.half_grid && half.fraction.hi == double(c.half_high)*0x1p-51 &&
              half.fraction.lo == double(c.low)*0x1p-103, "pi/1024 window");
    }
}
}  // namespace

int main() {
    check_origin();
    check_windows();
    using radix::backend::Op;
    using radix::elementary::detail::adaptive_trig;
    using radix::elementary::detail::adaptive_positive;
    using radix::elementary::detail::wide_positive;
    using radix::elementary::detail::wide_trig;
    struct Example { Op op; double y, x, expected; };
    // MPFR downward and upward results agree after rounding to binary64.
    constexpr Example cases[]{
        {Op::sin, 0x1.999999999999ap-4, 0x1.0000000000000p+0, 0x1.98eaecb8bcb2cp-4},
        {Op::sin, 0x1.6666666666666p-1, 0x1.0000000000000p+0, 0x1.49d6e694619b8p-1},
        {Op::sin, 0x1.0000000000000p+2, 0x1.0000000000000p+0, -0x1.837b9dddc1eaep-1},
        {Op::sin, 0x1.11fbb81e3945ap+19, 0x1.0000000000000p+0, -0x1.b74fe52af6b0ep-1},
        {Op::sin, 0x1.e62c4e38ff872p+215, 0x1.0000000000000p+0, -0x1.6d3eb1284fe39p-1},
        {Op::sin, 0x1.7e43c8800759cp+996, 0x1.0000000000000p+0, -0x1.a2c16b010e385p-1},
        {Op::sin, 0x1.0000000000000p-28, 0x1.0000000000000p+0, 0x1.0000000000000p-28},
        {Op::cos, 0x1.999999999999ap-3, 0x1.0000000000000p+0, 0x1.f5cb49577627ap-1},
        {Op::cos, -0x1.b333333333333p+0, 0x1.0000000000000p+0, -0x1.07df9f4a26c86p-3},
        {Op::cos, 0x1.921fb54442d18p+0, 0x1.0000000000000p+0, 0x1.1a62633145c07p-54},
        {Op::cos, 0x1.6c6cbc45dc8dep+5, 0x1.0000000000000p+0, -0x1.6d61b58c99c43p-61},
        {Op::cos, 0x1.fffffffffffffp+1023, 0x1.0000000000000p+0, -0x1.fffe62ecfab75p-1},
        {Op::tan, 0x1.0000000000000p-2, 0x1.0000000000000p+0, 0x1.05785a43c4c56p-2},
        {Op::tan, 0x1.921fb54442d18p+0, 0x1.0000000000000p+0, 0x1.d02967c31cdb5p+53},
        {Op::tan, -0x1.921fb54442d18p+0, 0x1.0000000000000p+0, -0x1.d02967c31cdb5p+53},
        {Op::tan, -0x1.0cccccccccccdp+1, 0x1.0000000000000p+0, 0x1.b5b880c6f419ep+0},
        {Op::tan, 0x1.5af1d78b58c40p+66, 0x1.0000000000000p+0, -0x1.b06fbbe995394p-1},
        {Op::tan, 0x1.7e43c8800759cp+996, 0x1.0000000000000p+0, 0x1.6be411f37ac77p+0},
        {Op::asin, 0x1.0000000000000p-3, 0x1.0000000000000p+0, 0x1.00abe0c129e1ep-3},
        {Op::asin, 0x1.0000000000000p-1, 0x1.0000000000000p+0, 0x1.0c152382d7366p-1},
        {Op::asin, -0x1.8000000000000p-1, 0x1.0000000000000p+0, -0x1.b235315c680dcp-1},
        {Op::asin, 0x1.fffffffffffffp-1, 0x1.0000000000000p+0, 0x1.921fb50442d18p+0},
        {Op::acos, -0x1.0000000000000p-3, 0x1.0000000000000p+0, 0x1.b235315c680dcp+0},
        {Op::acos, 0x1.0000000000000p-1, 0x1.0000000000000p+0, 0x1.0c152382d7366p+0},
        {Op::acos, -0x1.8000000000000p-1, 0x1.0000000000000p+0, 0x1.359d26f93b6c3p+1},
        {Op::acos, 0x1.fffffffffffffp-1, 0x1.0000000000000p+0, 0x1.0000000000000p-26},
        {Op::atan, -0x1.999999999999ap-3, 0x1.0000000000000p+0, -0x1.94441f8f7260cp-3},
        {Op::atan, 0x1.3333333333333p-1, 0x1.0000000000000p+0, 0x1.14b1dd5f90ce1p-1},
        {Op::atan, 0x1.8000000000000p+3, 0x1.0000000000000p+0, 0x1.7cd6f6dc59db4p+0},
        {Op::atan, -0x1.4adf4b7320335p+86, 0x1.0000000000000p+0, -0x1.921fb54442d18p+0},
        {Op::atan2, 0x1.8000000000000p-1, -0x1.0000000000000p+0, 0x1.3fc176b7a8560p+1},
        {Op::atan2, -0x1.999999999999ap-3, 0x1.0000000000000p-2, -0x1.5977a5103ea93p-1},
        {Op::atan2, -0x1.8000000000000p+1, -0x1.0000000000000p+0, -0x1.e47df3d0dd4d1p+0},
        {Op::atan2, 0x1.87e92154ef7acp-665, 0x1.c83e7ad4e6efep-632, 0x1.b7cdfd9d7bdbap-34},
        {Op::atan2, 0x1.4e718d7d7625ap+664, 0x1.6c2d4256ffcc3p+531, 0x1.921fb54442d18p+0},
    };
    bool repeated = false;
    for (const auto& c : cases) {
        const auto v = adaptive_trig(c.op, c.y, c.x, 32);
        check(v.bits > 32 && v.value == c.expected, "adaptive interval rounding");
        check(adaptive_trig(c.op, c.y, c.x).value == c.expected, "default interval rounding");
        const auto wide = wide_trig(c.op, c.y, c.x);
        if (wide) check(*wide == c.expected, "multiword trig rounding");
        if (std::abs(c.y) < 0x1p40) check(wide.has_value(), "multiword trig coverage");
        repeated |= v.bits >= 128;
    }
    check(repeated, "at least two precision increases");
    const auto tiny = std::numeric_limits<double>::denorm_min();
    // Bypass the public tiny-ratio shortcut. The angle is just below
    // 1.5 * tiny by about 2^-3222, beyond a 2048-bit fixed-point grid.
    const auto deep = adaptive_trig(Op::atan2, 3*tiny, 2.);
    check(deep.value == tiny && deep.bits > 2048, "deep interval refinement");
    check(!wide_trig(Op::atan2, 3*tiny, 2.), "multiword refuses unresolved midpoint");
    for (const double sign : {1., -1.}) {
        for (int i = 1; i < 32; i += 2) {
            const auto r = radix::elementary::atan2(sign*i*tiny, 2.);
            check(r == sign*(i/2)*tiny && std::signbit(r) == (sign < 0), "atan2 subnormal midpoint");
        }
    }
    const double epsilon = std::numeric_limits<double>::epsilon();
    check(radix::elementary::atan2(3*tiny, 2.-epsilon) == 2*tiny, "above subnormal midpoint");

    using radix::elementary::detail::single_midpoint;
    for (double m : {0x1p-150, 0x1.8p-149, 0x1.fffffep-127, 0x1.000001p-126, 0x1.ffffffp127}) {
        check(single_midpoint(m) && single_midpoint(-m), "binary32 midpoint grid");
        check(!single_midpoint(std::nextafter(m, 0.)) && !single_midpoint(std::nextafter(m, 0x1p128)),
              "binary32 midpoint neighbors");
    }
    check(!single_midpoint(0.) && !single_midpoint(-0.) && !single_midpoint(0x1.000001p128) &&
          !single_midpoint(std::numeric_limits<double>::infinity()), "binary32 grid limits");

    constexpr Example positive[]{
        {Op::exp, 0x1p-53, 1., 0x1.0000000000001p0},
        {Op::exp, -745., 1., 0x1p-1074},
        {Op::exp, 709.78, 1., 0x1.fe9ce5c4c52b4p+1023},
        {Op::exp2, -1074.5, 1., 0x1p-1074},
        {Op::expm1, 0x1p-52, 1., 0x1.0000000000001p-52},
        {Op::expm1, -37., 1., -0x1.fffffffffffffp-1},
        {Op::expm1, 709.75, 1., 0x1.ef85a11e73f2dp+1023},
        {Op::log, 0x1.fffffffffffffp-1, 1., -0x1p-53},
        {Op::log1p, -0x1p-52, 1., -0x1.0000000000001p-52},
        {Op::log1p, -0x1.fffffffffffffp-1, 1., -0x1.25e4f7b2737fap+5},
        {Op::log2, 0x1.0000000000001p0, 1., 0x1.71547652b82fdp-52},
        {Op::log10, 0x1p-1074, 1., -0x1.434e6420f4374p+8},
        {Op::pow, 0x1.0000000000001p0, 0x1p61, 0x1.9476504ba839ap+738},
        {Op::pow, 2., -1074.9, 0x1p-1074},
        {Op::pow, .5, -1023.99, 0x1.fc769e9b9c396p+1023},
    };
    bool doubled = false;
    for (const auto& c : positive) {
        const auto v = adaptive_positive(c.op, c.y, c.x);
        doubled |= v.bits > 128;
        check(v.value == c.expected, "expandable power/log/exp grid");
        check(wide_positive(c.op, c.y, c.x) == c.expected, "multiword power/log/exp");
    }
    check(doubled, "positive grid must increase precision");
    constexpr Example hyperbolic[]{
        {Op::sinh, 0x1.999999999999ap-4, 0., 0x1.9a487337b59b3p-4},
        {Op::cosh, 0x1.0000000000000p-26, 0., 0x1.0000000000001p+0},
        {Op::tanh, 0x1.3000000000000p+4, 0., 0x1.fffffffffffffp-1},
        {Op::asinh, 0x1.0000000000000p-26, 0., 0x1.0000000000000p-26},
        {Op::atanh, 0x1.fffffffffffffp-1, 0., 0x1.2b708872320e2p+4},
        {Op::acosh, 0x1.0000000000001p+0, 0., 0x1.6a09e667f3bccp-26},
        {Op::sinh, 0x1.6333333333333p+9, 0., 0x1.da98a7371610bp+1023},
        {Op::cosh, 0x1.6300000000000p+9, 0., 0x1.3e21a464507f9p+1023},
        {Op::acosh, 0x1.fffffffffffffp+1023, 0., 0x1.633ce8fb9f87ep+9},
        {Op::asinh, 0x1.fffffffffffffp+1023, 0., 0x1.633ce8fb9f87ep+9},
    };
    using radix::elementary::detail::adaptive_hyperbolic;
    for (const auto& c : hyperbolic) {
        check(adaptive_hyperbolic<double>(c.op, c.y) == c.expected, "hyperbolic grid");
        check(adaptive_hyperbolic<float>(c.op, c.y) == static_cast<float>(c.expected),
              "binary32 hyperbolic grid");
    }
    constexpr Example ties[]{
        {Op::pow, 3., 34., 0x1.d9fe779881944p+53},
        {Op::pow, 25., 11.5, 0x1.52d02c7e14af6p+53},
        {Op::pow, 262143., 3., 0x1.fffe800060000p+53},
        {Op::pow, 0x1.8p-214, 5., 0x1.e8p-1068},
        {Op::pow, 2., -1075., 0.},
    };
    for (const auto& c : ties) {
        const auto v = adaptive_positive(c.op, c.y, c.x);
        check(v.bits == 0 && v.value == c.expected, "exact dyadic power midpoint");
        check(radix::elementary::pow(c.y, c.x) == c.expected, "public power midpoint");
    }
}
