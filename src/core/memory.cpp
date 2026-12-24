#include <radix/core/memory.hpp>

#include <atomic>
#include <limits>
#include <new>

namespace radix::memory {

std::size_t checked_product(std::size_t a, std::size_t b) {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (b && a > limit / b)
        throw SizeOverflowError("size exceeds the addressable range");
    return a * b;
}

namespace detail {

namespace {

// Limit retained storage to 4 KiB of payload, even after a large burst.
// Live blocks never belong to the cache and may move between threads.
constexpr std::size_t capacity = 4096 / alignment;

#if defined(__MINGW32__)
// MinGW can retire emulated TLS before C++ thread destructors run.
// Independent shared slots let a late release bypass closed slots.
constinit std::atomic<void*> spares[capacity]{};
struct Drain {
    ~Drain() {
        for (auto& slot : spares)
            if (void* p = slot.exchange(&slot)) AlignedDelete{}(p);
    }
};
Drain drain;

void* take_spare() noexcept {
    for (auto& slot : spares) {
        void* p = slot.load(std::memory_order_relaxed);
        if (p && p != &slot && slot.compare_exchange_strong(p, nullptr, std::memory_order_acquire))
            return p;
    }
    return nullptr;
}

bool put_spare(void* p) noexcept {
    for (auto& slot : spares) {
        if (slot.load(std::memory_order_relaxed)) continue;
        void* empty = nullptr;
        if (slot.compare_exchange_strong(empty, p, std::memory_order_release)) return true;
    }
    return false;
}
#else
// Keep the retirement flag separate so that late thread destructors
// never access the stack once it has been drained.
constinit thread_local bool retired = false;
struct SpareBlocks {
    void* blocks[capacity]{};
    std::size_t count = 0;
    ~SpareBlocks() {
        retired = true;
        while (count) AlignedDelete{}(blocks[--count]);
    }
};
thread_local SpareBlocks spares;

void* take_spare() noexcept {
    if (retired || !spares.count) return nullptr;
    return spares.blocks[--spares.count];
}

bool put_spare(void* p) noexcept {
    if (retired || spares.count == capacity) return false;
    spares.blocks[spares.count++] = p;
    return true;
}
#endif

}  // namespace

void* acquire_small() {
    // Restart raw storage before reusing it for a different element type.
    if (void* p = take_spare()) return ::new (p) std::byte[alignment];
    return ::operator new(alignment, std::align_val_t{alignment});
}

void release_small(void* p) noexcept {
    if (!put_spare(p)) AlignedDelete{}(p);
}

void* allocate_bytes(std::size_t bytes) {
    if (!bytes) return nullptr;
    return ::operator new(bytes, std::align_val_t{alignment});
}

void AlignedDelete::operator()(void* p) const noexcept {
    ::operator delete(p, std::align_val_t{alignment});
}

}  // namespace detail
}  // namespace radix::memory
