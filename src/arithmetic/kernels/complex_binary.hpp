#pragma once

#include "complex.hpp"
#include "core/backend/simd/stream.hpp"

namespace radix::arithmetic::detail {

// Equal-length sums use the real kernel on interleaved components.
template <class L, backend::Op Kind, ComplexScalar T> struct ComplexBinary {
    using R = typename T::value_type;
    using V = typename L::V;
    static constexpr std::size_t width = sizeof(V) / sizeof(T);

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
            else
                L::store(c + 2 * i, L::sub(u, v));
        });
        return end;
    }

    static std::size_t run(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
        static_assert(Kind == backend::Op::add || Kind == backend::Op::subtract);
        return x.size() == 1 ? apply<true, false>(x, y, out) : apply<false, true>(x, y, out);
    }
};

} // namespace radix::arithmetic::detail
