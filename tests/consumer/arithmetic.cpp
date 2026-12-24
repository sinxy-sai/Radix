#include <radix/arithmetic.hpp>

int main() {
    const float a[]{1, 2, 3, 4, 5, 6, 7, 8}, b[]{2};
    auto y = radix::arithmetic::multiply<float>(a, b);
    const radix::arithmetic::BigInt z("4294967297");
    return y[7] == 16 && (z + 1).to_string() == "4294967298" ? 0 : 1;
}
