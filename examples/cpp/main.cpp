#include <radix/radix.hpp>

#include <iostream>

int main() {
    const double values[] = {1, 4, 9};
    const double offset[] = {1};
    auto roots = radix::elementary::sqrt<double>(values);
    auto shifted = radix::arithmetic::add<double>(roots, offset);
    const auto exponent = radix::elementary::log2(shifted[2]);
    std::cout << shifted[0] << ' ' << shifted[1] << ' ' << shifted[2] << '\n';
    using radix::arithmetic::BigInt;
    using radix::arithmetic::FixedPoint;
    const BigInt large("18446744073709551616");
    const auto gain = FixedPoint::from_ratio(3, 2);
    std::cout << (large + 1).to_string() << ' ' << gain.to_double() << ' '
              << radix::backend::name() << '\n';
    const auto length = radix::linalg::norm<double>(roots);
    std::cout << "dot = " << radix::linalg::dot<double>(roots, roots) << '\n';
    return length > 3 && length < 4 && radix::memory::is_aligned(shifted.data()) && exponent == 2 &&
           (large / 2).bit_length() == 64 && gain.raw() == 98304 ? 0 : 1;
}
