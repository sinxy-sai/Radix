#pragma once

#include <radix/core/buffer.hpp>
#include <radix/core/types.hpp>

namespace radix::memory::detail {

// Only for kernels that overwrite all lanes before exposing the result.
// Start the lifetime of the real elements without zeroing their storage.
struct BufferAccess {
    template<Real T>
    static Buffer<T> output(std::size_t n) {
        return Buffer<T>(n, typename Buffer<T>::ForOverwrite{});
    }
};

}  // namespace radix::memory::detail

namespace radix::backend {

enum class Op { none, abs, trunc, floor, ceil, round, add, subtract, multiply, divide,
                sqrt, exp, exp2, expm1, log, log2, log10, log1p, pow,
                sin, cos, tan, asin, acos, atan, atan2 };

template<Real T> using Unary = T (*)(T);
template<Real T> using Binary = T (*)(T, T);

// CPU and OS feature check. Keep SIMD instructions out of the dispatch unit.
bool avx2_enabled() noexcept;
bool avx512_enabled() noexcept;
bool vnni_enabled() noexcept;

}  // namespace radix::backend
