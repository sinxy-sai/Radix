#pragma once

#include "core/backend/simd/stream.hpp"

namespace radix::backend::simd {

// Keep the source at each argument position, including the payload of
// unordered comparisons. A singleton cannot overlap a larger output.
template <class L, Real T, class Fn>
std::size_t ternary_prefix(VectorView<T> a, VectorView<T> b, VectorView<T> c, std::span<T> dst,
                           Fn op) noexcept {
    constexpr auto lanes = sizeof(typename L::V) / sizeof(T);
    const auto end = dst.size() / lanes * lanes;
    if (!end) return 0;
    const auto blocks = [&]<bool A, bool B, bool C>() {
        const auto group = [&](std::size_t i) {
            const auto x = A ? L::splat(a[0]) : L::load(a.data() + i);
            const auto y = B ? L::splat(b[0]) : L::load(b.data() + i);
            const auto z = C ? L::splat(c[0]) : L::load(c.data() + i);
            L::store(dst.data() + i, op(x, y, z));
        };
        stream_groups<lanes>(end, dst, a, b, group, c);
    };
    const auto singletons = (a.size() == 1 ? 1 : 0) | (b.size() == 1 ? 2 : 0) | (c.size() == 1 ? 4 : 0);
    switch (singletons) {
        case 0:
            blocks.template operator()<false, false, false>();
            break;
        case 1:
            blocks.template operator()<true, false, false>();
            break;
        case 2:
            blocks.template operator()<false, true, false>();
            break;
        case 3:
            blocks.template operator()<true, true, false>();
            break;
        case 4:
            blocks.template operator()<false, false, true>();
            break;
        case 5:
            blocks.template operator()<true, false, true>();
            break;
        case 6:
            blocks.template operator()<false, true, true>();
            break;
    }
    return end;
}

} // namespace radix::backend::simd
