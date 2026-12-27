#pragma once

#include <cstddef>
#include <memory_resource>
#include <new>

namespace radix::memory {

// Borrowed resources must outlive their arrays and workspaces. The default
// resource reuses the same aligned storage pool as Buffer.
[[nodiscard]] std::pmr::memory_resource& resource() noexcept;

// Only inactive storage is counted or released. Per-thread on native TLS
// platforms, shared small-block slots on MinGW.
[[nodiscard]] std::size_t cached_bytes() noexcept;
void clear_cache() noexcept;

namespace detail {
struct ArrayAccess;

// Keep vector's ownership and allocator propagation rules. In the private
// output constructor, default insertion begins each object's lifetime
// without clearing trivial elements. Public arrays explicitly fill with T{}.
template <class T> struct ArrayAllocator {
    using value_type = T;
    std::pmr::memory_resource* upstream;

    explicit ArrayAllocator(std::pmr::memory_resource& r) noexcept : upstream(&r) {}
    template <class U> ArrayAllocator(const ArrayAllocator<U>& other) noexcept : upstream(other.upstream) {}

    [[nodiscard]] T* allocate(std::size_t count) {
        return std::pmr::polymorphic_allocator<T>(upstream).allocate(count);
    }
    void deallocate(T* p, std::size_t count) noexcept {
        std::pmr::polymorphic_allocator<T>(upstream).deallocate(p, count);
    }
    template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
    template <class U> bool operator==(const ArrayAllocator<U>& other) const noexcept {
        return *upstream == *other.upstream;
    }
};
} // namespace detail

} // namespace radix::memory
