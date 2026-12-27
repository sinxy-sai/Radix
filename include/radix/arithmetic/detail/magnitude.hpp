#pragma once

#include <radix/core/memory.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace radix::arithmetic::detail {

// A short magnitude has room for four 64-bit pairs and a carry.
// Inactive words are zero, so all four pairs can be read unconditionally.
// Larger values own one allocation. Length selects the active member.
class Magnitude {
public:
    static constexpr std::size_t limit = 10;

private:
    using Word = std::uint32_t;
    struct Short { Word words[limit]; };
    struct Heap { Word* words; std::size_t capacity; };
    union Storage {
        Short local;
        Heap heap;
    } storage_{Short{}};
    std::size_t size_{};

    static Heap allocate(std::size_t n);
    static void release(Heap block) noexcept;
    void resize_heap(std::size_t n);

public:
    Magnitude() = default;
    Magnitude(const Magnitude& src) : size_(src.size_) {
        if (local()) storage_ = src.storage_;
        else {
            storage_.heap = allocate(size_);
            std::copy_n(src.data(), size_, storage_.heap.words);
        }
    }
    Magnitude(Magnitude&& src) noexcept : storage_(src.storage_), size_(src.size_) {
        src.storage_.local = Short{};
        src.size_ = 0;
    }
    Magnitude& operator=(Magnitude value) noexcept {
        swap(value);
        return *this;
    }
    ~Magnitude() {
        if (!local()) release(storage_.heap);
    }
    void swap(Magnitude& other) noexcept {
        std::swap(storage_, other.storage_);
        std::swap(size_, other.size_);
    }
    bool operator==(const Magnitude& other) const noexcept {
        return size_ == other.size_ && std::equal(data(), data() + size_, other.data());
    }

    [[nodiscard]] bool local() const noexcept { return size_ <= limit; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    Word* data() noexcept { return local() ? storage_.local.words : storage_.heap.words; }
    const Word* data() const noexcept { return local() ? storage_.local.words : storage_.heap.words; }
    Word* begin() noexcept { return data(); }
    Word* end() noexcept { return data() + size_; }
    Word& operator[](std::size_t i) noexcept { return data()[i]; }
    Word operator[](std::size_t i) const noexcept { return data()[i]; }
    Word back() const noexcept { return data()[size_ - 1]; }

    void resize(std::size_t n) {
        if (local() && n <= limit) {
            if (n < size_) std::fill(storage_.local.words + n, storage_.local.words + size_, 0);
            size_ = n;
        } else {
            resize_heap(n);
        }
    }
    void push_back(Word value) {
        if (size_ < limit) storage_.local.words[size_++] = value;
        else {
            resize_heap(size_ + 1);
            storage_.heap.words[size_ - 1] = value;
        }
    }
    // Allocate a new result whose active words will all be written by
    // the caller. Arithmetic never reads the uninitialized heap prefix.
    void prepare_result(std::size_t n) {
        assert(empty());
        if (n > limit) storage_.heap = allocate(n);
        size_ = n;
    }
    void normalize() noexcept {
        auto n = size_;
        const auto* p = data();
        while (n && !p[n - 1]) --n;
        if (!local() && n <= limit) resize_heap(n);
        else size_ = n;
    }
};

}  // namespace radix::arithmetic::detail
