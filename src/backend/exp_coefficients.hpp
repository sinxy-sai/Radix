#pragma once

#include <array>

namespace radix::backend::exp_constants {

inline constexpr double inv_ln2 = 0x1.71547652b82fep+0;
inline constexpr double ln2_head = 0x1.62e42fep-1;
inline constexpr double ln2_tail = 0x1.f473de6af278fp-30;
inline constexpr auto reciprocal_factorials = [] {
    std::array<double, 17> c{};
    c[0] = 1;
    for (int i = 1; i <= 16; ++i) c[i] = c[i - 1] / i;
    return c;
}();

}  // namespace radix::backend::exp_constants
