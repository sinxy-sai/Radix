#pragma once

#include "core/array/line.hpp"
#include "core/backend/operations.hpp"

namespace radix::backend {

template <Real T> bool interleaved(Op op, std::size_t count, T* dst, const T* x, const T* y) noexcept;

namespace avx512 {
template <Real T> bool interleaved(Op op, std::size_t count, T* dst, const T* x, const T* y) noexcept;
}

// A copy in both directions costs more than one cheap scalar operation.
// Keep dense or uniformly reversed views on their contiguous vector kernel.
template <Op K, auto Scalar, Real T, std::size_t... I>
constexpr radix::detail::DirectLine<T> direct_line(std::index_sequence<I...>) {
    if constexpr (K == Op::add || K == Op::subtract || K == Op::multiply || K == Op::divide || K == Op::abs ||
                  K == Op::negate || K == Op::sqrt || K == Op::copysign) {
        return +[](std::size_t start, std::size_t count, radix::detail::Line<T> out,
                   const radix::detail::Line<const T>* input) {
            const auto end = start + count;
            if (out.step == 2 && ((input[I].step == 2) && ...)) {
                const T* y = sizeof...(I) == 2 ? input[1].at(start) : nullptr;
                if (interleaved(K, count, out.at(start), input[0].at(start), y)) return true;
                if constexpr (K == Op::sqrt) return false;
                for (auto i = start; i < end; ++i) out.data[2 * i] = Scalar(input[I].data[2 * i]...);
            } else {
                if constexpr (K == Op::sqrt) return false;
                for (auto i = start; i < end; ++i) *out.at(i) = Scalar(*input[I].at(i)...);
            }
            return true;
        };
    } else
        return nullptr;
}

} // namespace radix::backend
