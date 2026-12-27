#include <radix/arithmetic/detail/magnitude.hpp>

namespace radix::arithmetic {

detail::Magnitude::Heap detail::Magnitude::allocate(std::size_t n) {
    constexpr auto small = memory::alignment / sizeof(Word);
    if (n <= small) return {static_cast<Word*>(memory::detail::acquire_small()), small};
    return {static_cast<Word*>(memory::detail::allocate_bytes(memory::checked_product(n, sizeof(Word)))), n};
}

void detail::Magnitude::release(Heap block) noexcept {
    if (block.capacity == memory::alignment / sizeof(Word)) memory::detail::release_small(block.words);
    else memory::detail::release_bytes(block.words, block.capacity * sizeof(Word));
}

void detail::Magnitude::resize_heap(std::size_t n) {
    // Grow before releasing any storage. Returning to inline storage on
    // shrink cannot allocate, including during normalization.
    if (n <= limit) {
        const auto old = storage_.heap;
        storage_.local = Short{};
        std::copy_n(old.words, n, storage_.local.words);
        release(old);
    } else {
        if (local() || n > storage_.heap.capacity) {
            const auto next = allocate(std::max(n, size_ + size_ / 2));
            std::copy_n(data(), size_, next.words);
            if (!local()) release(storage_.heap);
            storage_.heap = next;
        }
        if (n > size_) std::fill(storage_.heap.words + size_, storage_.heap.words + n, 0);
    }
    size_ = n;
}

} // namespace radix::arithmetic
