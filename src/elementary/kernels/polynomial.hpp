#pragma once

#include "core/backend/compensated.hpp"
#include "elementary/tables/minimax.hpp"
#include <cstddef>

namespace radix::backend::math {

// Estrin grouping. All linear pairs and powers can be evaluated in parallel.
// Ops::madd explicitly selects fused or separate multiply and add.
template<class Ops, std::size_t N, class V>
RADIX_KERNEL_INLINE V polynomial(const double (&c)[N], const V& x) noexcept {
    static_assert(N == 6 || N == 8 || N == 10 || N == 12 || N == 16);
    const V z = x * x;
    const auto pair = [&](int i) { return Ops::madd(V{c[i + 1]}, x, V{c[i]}); };
    if constexpr (N == 6) {
        return Ops::madd(z, Ops::madd(z, pair(4), pair(2)), pair(0));
    } else {
        const auto block = [&](int i) { return Ops::madd(z, pair(i + 2), pair(i)); };
        const V w = z * z;
        const V first = Ops::madd(w, block(4), block(0));
        if constexpr (N == 8) return first;
        else if constexpr (N == 10) return Ops::madd(w * w, pair(8), first);
        else if constexpr (N == 12) return Ops::madd(w * w, block(8), first);
        else return Ops::madd(w * w, Ops::madd(w, block(12), block(8)), first);
    }
}

}  // namespace radix::backend::math
