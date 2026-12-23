#include <radix/radix.hpp>

#include <iostream>

int main() {
    const double values[] = {1, 4, 9};
    const double offset[] = {1};
    auto roots = radix::elementary::sqrt<double>(values);
    auto shifted = radix::arithmetic::add<double>(roots, offset);
    const auto exponent = radix::elementary::log2(shifted[2]);
    std::cout << shifted[0] << ' ' << shifted[1] << ' ' << shifted[2] << '\n';
    return radix::memory::is_aligned(shifted.data()) && exponent == 2 ? 0 : 1;
}
