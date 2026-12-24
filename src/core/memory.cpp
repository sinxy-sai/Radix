#include <radix/core/memory.hpp>

#include <atomic>
#include <limits>
#include <new>
#include <utility>

namespace radix::memory {

std::size_t checked_product(std::size_t a, std::size_t b) {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (b && a > limit / b)
        throw SizeOverflowError("size exceeds the addressable range");
    return a * b;
}

namespace detail {

namespace {

#if defined(__MINGW32__)
// MinGW can retire emulated TLS before running C++ thread destructors.
// Share one spare instead. Its own address marks shutdown, so later
// destruction of static buffers goes straight to aligned delete.
constinit std::atomic<void*> spare{nullptr};
struct Drain {
    ~Drain() {
        if (void* p = spare.exchange(&spare)) AlignedDelete{}(p);
    }
};
Drain drain;

void* take_spare() noexcept {
    void* p = spare.load(std::memory_order_relaxed);
    if (p && p != &spare && spare.compare_exchange_strong(p, nullptr, std::memory_order_acquire))
        return p;
    return nullptr;
}

bool put_spare(void* p) noexcept {
    void* empty = nullptr;
    return spare.compare_exchange_strong(empty, p, std::memory_order_release);
}
#else
// One free alignment-sized block per thread, independent of element type.
// A buffer may be destroyed on a different thread from the allocating one.
constinit thread_local bool retired = false;
struct SpareBlock {
    void* p = nullptr;
    ~SpareBlock() {
        retired = true;
        if (p) AlignedDelete{}(p);
    }
};
thread_local SpareBlock spare;

void* take_spare() noexcept {
    return retired ? nullptr : std::exchange(spare.p, nullptr);
}

bool put_spare(void* p) noexcept {
    if (retired || spare.p) return false;
    spare.p = p;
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
