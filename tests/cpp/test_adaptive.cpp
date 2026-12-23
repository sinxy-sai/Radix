#include "check.hpp"
#include "elementary/adaptive.hpp"
#include <radix/elementary.hpp>

#include <cmath>
#include <limits>

int main() {
    using radix::backend::Op;
    using radix::elementary::detail::adaptive_trig;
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
        repeated |= v.bits >= 128;
    }
    check(repeated, "at least two precision increases");
    const auto tiny = std::numeric_limits<double>::denorm_min();
    // Bypass the public tiny-ratio shortcut. The angle is just below
    // 1.5 * tiny by about 2^-3222, beyond a 2048-bit fixed-point grid.
    const auto deep = adaptive_trig(Op::atan2, 3*tiny, 2.);
    check(deep.value == tiny && deep.bits > 2048, "deep interval refinement");
    for (const double sign : {1., -1.}) {
        for (int i = 1; i < 32; i += 2) {
            const auto r = radix::elementary::atan2(sign*i*tiny, 2.);
            check(r == sign*(i/2)*tiny && std::signbit(r) == (sign < 0), "atan2 subnormal midpoint");
        }
    }
    const double epsilon = std::numeric_limits<double>::epsilon();
    check(radix::elementary::atan2(3*tiny, 2.-epsilon) == 2*tiny, "above subnormal midpoint");
}
