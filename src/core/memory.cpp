#include <radix/core/memory.hpp>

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

void* allocate_bytes(std::size_t bytes) {
    if (!bytes) return nullptr;
    return ::operator new(bytes, std::align_val_t{alignment});
}

void AlignedDelete::operator()(void* p) const noexcept {
    ::operator delete(p, std::align_val_t{alignment});
}

}  // namespace detail
}  // namespace radix::memory
