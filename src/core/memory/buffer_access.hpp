#pragma once

#include <radix/core/buffer.hpp>
#include <radix/core/types.hpp>

namespace radix::memory::detail {

// Only for kernels that overwrite all lanes before exposing the result.
    // For implicit-lifetime elements the allocation needs no clearing pass.
struct BufferAccess {
    template<Storage T>
    static Buffer<T> output(std::size_t n) {
        if constexpr (Buffer<T>::can_overwrite)
            return Buffer<T>(n, typename Buffer<T>::ForOverwrite{});
        else return Buffer<T>(n);
    }

    // An opaque cookie lets foreign owners return a block without
    // knowing the size classes or allocation policy.
    template<Storage T>
    static std::size_t cookie(const Buffer<T>& buffer) noexcept {
        return buffer.size() <= Buffer<T>::small_limit ? 0 : buffer.size() * sizeof(T);
    }
    static void release(void* address, std::size_t cookie) noexcept {
        if (cookie) release_bytes(address, cookie);
        else release_small(address);
    }

    // The Python capsule takes over exactly the allocation and its
    // matching release function. No heap-allocated Buffer wrapper.
    template<Storage T>
    static T* detach(Buffer<T>& buffer) noexcept {
        static_assert(std::is_trivially_destructible_v<T>);
        buffer.size_ = 0;
        return buffer.data_.release();
    }
};

}  // namespace radix::memory::detail
