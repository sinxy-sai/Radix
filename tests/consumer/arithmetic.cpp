#include <radix/arithmetic.hpp>

int main() {
    const float a[]{1, 2, 3, 4, 5, 6, 7, 8}, b[]{2};
    auto y = radix::arithmetic::multiply<float>(a, b);
    const auto [q, r] = radix::arithmetic::divmod<float>(a, b);
    auto mask = radix::arithmetic::less<float>(r.span(), b);
    if (q[2] != 1 || r[2] != 1 || mask[2] != radix::Mask::yes) return 2;
    if (radix::arithmetic::ieee_remainder(-3.f, 2.f) != 1) return 3;
    const radix::arithmetic::BigInt z("4294967297");
    return y[7] == 16 && (z + 1).to_string() == "4294967298" ? 0 : 1;
}
