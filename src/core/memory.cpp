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
// A trivial stack avoids dynamic TLS guards on each hit. The count just
// beyond capacity denotes an inactive cache, including after thread exit.
constexpr std::size_t inactive = capacity + 1;
struct SpareBlocks {
    std::size_t count;
    void* blocks[capacity];
};
constinit thread_local SpareBlocks spares{inactive, {}};
constinit thread_local bool retired = false;

struct Drain {
    ~Drain() {
        retired = true;
        auto count = spares.count;
        spares.count = inactive;
        while (count) AlignedDelete{}(spares.blocks[--count]);
    }
};

// The first release on this thread may own a buffer allocated elsewhere.
#ifdef _MSC_VER
__declspec(noinline)
#endif
void release_uncached(void* p) noexcept {
    if (spares.count == capacity || retired) {
        AlignedDelete{}(p);
        return;
    }
    thread_local Drain drain;
    (void)drain;
    spares.blocks[0] = p;
    spares.count = 1;
}
#endif

}  // namespace

void* acquire_small() {
    // Restart raw storage before reusing it for a different element type.
#if defined(__MINGW32__)
    if (void* p = take_spare()) return ::new (p) std::byte[alignment];
#else
    // Unsigned subtraction excludes both empty and inactive in one test.
    const auto last = spares.count - 1;
    if (last < capacity) {
        spares.count = last;
        return ::new (spares.blocks[last]) std::byte[alignment];
    }
#endif
    return ::operator new(alignment, std::align_val_t{alignment});
}

void release_small(void* p) noexcept {
#if defined(__MINGW32__)
    if (!put_spare(p)) AlignedDelete{}(p);
#else
    const auto count = spares.count;
    if (count < capacity) {
        spares.blocks[count] = p;
        spares.count = count + 1;
    } else {
        release_uncached(p);
    }
#endif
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
