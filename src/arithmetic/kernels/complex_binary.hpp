#pragma once

#include "complex.hpp"
#include "core/backend/simd/stream.hpp"
#include <radix/arithmetic/complex.hpp>

namespace radix::arithmetic::detail {

// L extends RealLanes with interleaved broadcasts, products and a
// finiteness check. The scalar and SIMD paths round both products
// separately. Do not contract either diagonal into an FMA.
template <class L, backend::Op Kind, ComplexScalar T> struct ComplexBinary {
    using R = typename T::value_type;
    using V = typename L::V;
    static constexpr std::size_t width = sizeof(V) / sizeof(T);

    RADIX_COLD static void exceptional(VectorView<T> x, VectorView<T> y, std::span<T> out,
                                       std::size_t i) noexcept {
        for (auto j = i; j < i + width; ++j)
            out[j] = arithmetic::multiply(x[x.size() == 1 ? 0 : j], y[y.size() == 1 ? 0 : j]);
    }

    template <bool Left, bool Right>
    static std::size_t apply(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
        const auto* a = reinterpret_cast<const R*>(x.data());
        const auto* b = reinterpret_cast<const R*>(y.data());
        auto* c = reinterpret_cast<R*>(out.data());
        const auto factor = L::repeat(Left ? x[0] : Right ? y[0] : T{});
        const auto end = out.size() / width * width;
        backend::simd::stream_groups<width>(end, out, x, y, [&](std::size_t i) {
            const auto u = Left ? factor : L::load(a + 2 * i);
            const auto v = Right ? factor : L::load(b + 2 * i);
            if constexpr (Kind == backend::Op::add)
                L::store(c + 2 * i, L::add(u, v));
            else if constexpr (Kind == backend::Op::subtract)
                L::store(c + 2 * i, L::sub(u, v));
            else {
                const auto z = L::product(u, v);
                // Check before the store: either input may alias out.
                if (L::finite(z))
                    L::store(c + 2 * i, z);
                else
                    exceptional(x, y, out, i);
            }
        });
        return end;
    }

    static std::size_t run(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
        if constexpr (Kind == backend::Op::multiply) {
            if (x.size() == y.size()) return apply<false, false>(x, y, out);
        }
        return x.size() == 1 ? apply<true, false>(x, y, out) : apply<false, true>(x, y, out);
    }
};

} // namespace radix::arithmetic::detail
