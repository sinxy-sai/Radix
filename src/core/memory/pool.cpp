#include <radix/core/allocator.hpp>
#include <radix/core/memory.hpp>

#include <atomic>
#include <new>
#include <utility>

namespace radix::memory {

namespace detail {

namespace {

// Limit single-cache-line storage to 4 KiB, even after a large burst.
// Live blocks never belong to the cache and may move between threads.
constexpr std::size_t capacity = 4096 / alignment;
constexpr std::size_t array_limit = 4 * 1024 * 1024;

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

// Ten small classes retain less than 128 KiB per thread. One additional
// slot serves larger requests. Over 4 MiB, require a repeated size and
// a reservation against a shared budget. Never retain live allocations.
struct SpareArray {
    void* address;
    std::size_t bytes;
};
constexpr std::size_t repeat_limit = 16 * 1024 * 1024;
constexpr std::size_t repeat_budget = 32 * 1024 * 1024;
constinit thread_local SpareArray arrays[11]{};
constinit thread_local std::size_t last_large{};
constinit std::atomic<std::size_t> retained{};

bool admit(std::size_t bytes) noexcept {
    if (bytes <= 65536) return true;
    const auto previous = std::exchange(last_large, bytes);
    if (bytes <= array_limit) return true;
    if (bytes > repeat_limit || previous != bytes) return false;
    // Only the byte count is shared. All addresses stay local to the thread.
    auto held = retained.load(std::memory_order_relaxed);
    while (held <= repeat_budget - bytes) {
        if (retained.compare_exchange_weak(held, held + bytes, std::memory_order_relaxed)) return true;
    }
    return false;
}

void* take(SpareArray& entry) noexcept {
    auto* p = std::exchange(entry.address, nullptr);
    if (p && entry.bytes > array_limit) retained.fetch_sub(entry.bytes, std::memory_order_relaxed);
    return p;
}

void clear_arrays() noexcept {
    last_large = 0;
    for (auto& entry : arrays)
        if (void* p = take(entry)) AlignedDelete{}(p);
}

SpareArray& spare(std::size_t bytes) noexcept {
    return arrays[bytes > 65536 ? 10 : std::bit_width(bytes - 1) - 7];
}

struct Drain {
    ~Drain() {
        retired = true;
        auto count = spares.count;
        spares.count = inactive;
        if (count < inactive)
            while (count) AlignedDelete{}(spares.blocks[--count]);
        clear_arrays();
    }
};

void ensure_drain() noexcept {
    thread_local Drain drain;
    (void)drain;
}

// The first release on this thread may own a buffer allocated elsewhere.
#ifdef _MSC_VER
__declspec(noinline)
#endif
void release_uncached(void* p) noexcept {
    if (spares.count == capacity || retired) {
        AlignedDelete{}(p);
        return;
    }
    ensure_drain();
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
#if !defined(__MINGW32__)
    if (bytes > alignment && bytes <= repeat_limit && !retired) {
        auto& entry = spare(bytes);
        if (entry.bytes == bytes && entry.address) return ::new (take(entry)) std::byte[bytes];
    }
#endif
    void* p = ::operator new(bytes, std::align_val_t{alignment});
#if defined(_WIN32)
    // First stores through wide vector instructions can stall on each new
    // page. Fault in cold large outputs with simple stores before the kernel.
    if (bytes > array_limit) {
        auto* data = static_cast<std::byte*>(p);
        for (std::size_t offset = 0; offset < bytes; offset += 4096) data[offset] = std::byte{};
    }
#endif
    return p;
}

void release_bytes(void* p, std::size_t bytes) noexcept {
#if !defined(__MINGW32__)
    if (bytes > alignment && !retired && admit(bytes)) {
        ensure_drain();
        auto& entry = spare(bytes);
        auto* previous = take(entry);
        entry = {p, bytes};
        if (!previous) return;
        p = previous;
    }
#else
    (void)bytes;
#endif
    AlignedDelete{}(p);
}

}  // namespace detail

std::size_t cached_bytes() noexcept {
    using namespace detail;
    std::size_t bytes = 0;
#if defined(__MINGW32__)
    for (auto& slot : spares) {
        auto* p = slot.load(std::memory_order_relaxed);
        if (p && p != &slot) bytes += alignment;
    }
#else
    if (spares.count < inactive) bytes += spares.count * alignment;
    for (const auto& entry : arrays)
        if (entry.address) bytes += entry.bytes;
#endif
    return bytes;
}

void clear_cache() noexcept {
    using namespace detail;
#if defined(__MINGW32__)
    for (auto& slot : spares) {
        auto* p = slot.load(std::memory_order_relaxed);
        if (p && p != &slot && slot.compare_exchange_strong(p, nullptr, std::memory_order_acquire))
            AlignedDelete{}(p);
    }
#else
    if (spares.count < inactive)
        while (spares.count) AlignedDelete{}(spares.blocks[--spares.count]);
    clear_arrays();
#endif
}

}  // namespace radix::memory
