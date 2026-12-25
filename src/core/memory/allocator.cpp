#include <radix/core/allocator.hpp>
#include <radix/core/memory.hpp>

#include <algorithm>
#include <new>

namespace radix::memory {
namespace {

class PoolResource final : public std::pmr::memory_resource {
    void* do_allocate(std::size_t bytes, std::size_t align) override {
        if (align > alignment) return ::operator new(std::max(bytes, std::size_t{1}), std::align_val_t{align});
        if (bytes <= alignment) return detail::acquire_small();
        return detail::allocate_bytes(checked_product(bytes, 1));
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t align) noexcept override {
        if (align > alignment) ::operator delete(p, std::align_val_t{align});
        else if (bytes <= alignment) detail::release_small(p);
        else detail::release_bytes(p, bytes);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};

}  // namespace

std::pmr::memory_resource& resource() noexcept {
    static PoolResource pool;
    return pool;
}

}  // namespace radix::memory
