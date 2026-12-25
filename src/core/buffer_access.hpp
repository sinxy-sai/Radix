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

    // The Python capsule takes over exactly the allocation and its
    // matching release function. No heap-allocated Buffer wrapper.
    template<Scalar T>
    static T* detach(Buffer<T>& buffer) noexcept {
        static_assert(std::is_trivially_destructible_v<T>);
        buffer.size_ = 0;
        return buffer.data_.release();
    }
};

}  // namespace radix::memory::detail
