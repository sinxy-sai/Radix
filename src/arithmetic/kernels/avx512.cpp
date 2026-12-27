#include "core/backend/simd/real512.hpp"
#include "basic.hpp"
#include "remainder.hpp"
#include "ternary.hpp"

namespace radix::backend::avx512 {

template <Real T>
std::size_t remainder_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                             std::span<T> second) noexcept {
    return simd::Remainder<RealLanes<T>, T>::prefix(op, a, b, out, second);
}

template std::size_t remainder_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                                      std::span<float>) noexcept;
template std::size_t remainder_prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                                      std::span<double>) noexcept;

template <Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    return simd::Basic<RealLanes<T>, T>::prefix(op, a, b, out);
}

template std::size_t arithmetic_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t arithmetic_prefix(Op, VectorView<double>, VectorView<double>,
                                       std::span<double>) noexcept;

template <Op op, Real T>
static std::size_t ternary(VectorView<T> a, VectorView<T> b, VectorView<T> c, std::span<T> out) noexcept {
    using L = RealLanes<T>;
    return simd::ternary_prefix<L>(a, b, c, out, [](auto x, auto y, auto z) {
        if constexpr (op == Op::clip)
            return simd::Basic<L, T>::clip(x, y, z);
        else if constexpr (op == Op::multiply_add)
            return L::add(L::mul(x, y), z);
        else
            return L::fused(x, y, z);
    });
}

template <Real T>
std::size_t ternary_prefix(Op op, VectorView<T> a, VectorView<T> b, VectorView<T> c,
                           std::span<T> out) noexcept {
    switch (op) {
        case Op::clip:
            return ternary<Op::clip>(a, b, c, out);
        case Op::multiply_add:
            return ternary<Op::multiply_add>(a, b, c, out);
        case Op::fma:
            return ternary<Op::fma>(a, b, c, out);
        default:
            return 0;
    }
}

template std::size_t ternary_prefix(Op, VectorView<float>, VectorView<float>, VectorView<float>,
                                    std::span<float>) noexcept;
template std::size_t ternary_prefix(Op, VectorView<double>, VectorView<double>, VectorView<double>,
                                    std::span<double>) noexcept;

} // namespace radix::backend::avx512
