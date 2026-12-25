#pragma once

#include <radix/core/error.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>

namespace radix::memory {

// Applies to the first element of a nonempty Radix allocation, not to borrowed views.
inline constexpr std::size_t alignment = 64;

[[nodiscard]] inline bool is_aligned(const void* p, std::size_t boundary = alignment) noexcept {
    return p && std::has_single_bit(boundary)
             && reinterpret_cast<std::uintptr_t>(p) % boundary == 0;
}

// Check dimensions and byte counts before multiplying. A contiguous object
// must also fit in the signed address range used by views and Python.
[[nodiscard]] std::size_t checked_product(std::size_t a, std::size_t b);

namespace detail {
struct BufferAccess;
[[nodiscard]] void* allocate_bytes(std::size_t bytes);
void release_bytes(void* p, std::size_t bytes) noexcept;
[[nodiscard]] void* acquire_small();
void release_small(void* p) noexcept;
struct AlignedDelete {
    void operator()(void* p) const noexcept;
};
}  // namespace detail

}  // namespace radix::memory
