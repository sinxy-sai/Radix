#pragma once

#include <radix/core/memory.hpp>
#include <radix/core/types.hpp>

#include <memory>
#include <type_traits>
#include <utility>

namespace radix {

// Fixed-size contiguous storage. A copy owns independent elements, a move
// transfers the allocation and leaves the source empty.
template<Storage T>
class Buffer {
    static_assert(alignof(T) <= memory::alignment);

    static constexpr std::size_t small_limit = memory::alignment / sizeof(T);
    static T* allocate(std::size_t count) {
        if (count <= small_limit)
            return count ? static_cast<T*>(memory::detail::acquire_small()) : nullptr;
        const auto bytes = memory::checked_product(count, sizeof(T));
        return static_cast<T*>(memory::detail::allocate_bytes(bytes));
    }

public:
    Buffer() noexcept = default;
    explicit Buffer(std::size_t count) : data_(allocate(count)), size_(count) {
        if (size_) std::uninitialized_value_construct_n(data(), size_);
    }
    explicit Buffer(VectorView<T> values) : data_(allocate(values.size())), size_(values.size()) {
        if (size_) std::uninitialized_copy_n(values.data(), size_, data());
    }
    Buffer(const Buffer& other) : Buffer(other.span()) {}
    Buffer(Buffer&& other) noexcept
        : data_(std::move(other.data_)), size_(std::exchange(other.size_, 0)) {}
    Buffer& operator=(Buffer other) noexcept {
        data_.swap(other.data_);
        std::swap(size_, other.size_);
        return *this;
    }
    ~Buffer() {
        if (size_) {
            std::destroy_n(data(), size_);
            if (size_ <= small_limit) memory::detail::release_small(data_.release());
            else memory::detail::release_bytes(data_.release(), size_ * sizeof(T));
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return !size_; }
    [[nodiscard]] T* data() noexcept { return data_.get(); }
    [[nodiscard]] const T* data() const noexcept { return data_.get(); }
    [[nodiscard]] std::span<T> span() & noexcept { return {data(), size_}; }
    [[nodiscard]] VectorView<T> span() const & noexcept { return {data(), size_}; }
    VectorView<T> span() const && = delete;

    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }
    T* begin() noexcept { return data(); }
    const T* begin() const noexcept { return data(); }
    T* end() noexcept { return data() + size_; }
    const T* end() const noexcept { return data() + size_; }

private:
    friend struct memory::detail::BufferAccess;
    struct ForOverwrite {};
    // Both fresh allocation and restarting a std::byte array in a pooled
    // block implicitly create objects of implicit-lifetime types (C++20).
    // std::complex has a nontrivial zeroing default constructor but its
    // trivial copy constructor and destructor also satisfy that rule.
    static constexpr bool can_overwrite =
        std::is_trivially_copy_constructible_v<T> && std::is_trivially_destructible_v<T>;
    Buffer(std::size_t count, ForOverwrite) requires can_overwrite
        : data_(allocate(count)), size_(count) {}

    std::unique_ptr<T[], memory::detail::AlignedDelete> data_;
    std::size_t size_{};
};

}  // namespace radix
