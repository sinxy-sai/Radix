#pragma once

#include <radix/core/allocator.hpp>
#include <radix/core/view.hpp>
#include <memory_resource>
#include <utility>
#include <vector>

namespace radix {

// Owning C-order array. Copying an Array makes an independent allocation.
template <Storage T> class Array {
public:
    explicit Array(Shape shape, std::pmr::memory_resource& resource = memory::resource())
        : shape_(std::move(shape)), data_(count(shape_), T{}, Allocator(resource)) {}
    Array(const Array& other) : shape_(other.shape_), data_(other.data_, other.data_.get_allocator()) {}
    Array(Array&&) noexcept = default;
    Array& operator=(const Array& other) {
        if (this == &other) return *this;
        auto next = other.shape_;
        data_ = other.data_;
        shape_.swap(next);
        return *this;
    }
    Array& operator=(Array&& other) {
        if (this == &other) return *this;
        // Moving across memory resources can throw. Transfer the shape
        // only once the target resource has accepted the new storage.
        data_ = std::move(other.data_);
        shape_ = std::move(other.shape_);
        other.shape_.clear();
        other.data_.clear();
        return *this;
    }

    [[nodiscard]] const Shape& shape() const {
        // Rank zero owns one element. Only a moved-from array has
        // neither a dimension nor data. Avoid allocating {0} on every
        // transfer of an array between registers and its final owner.
        if (!shape_.empty() || !data_.empty()) return shape_;
        static const Shape empty{0};
        return empty;
    }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }
    [[nodiscard]] std::span<T> span() & noexcept { return data_; }
    [[nodiscard]] VectorView<T> span() const& noexcept { return data_; }
    VectorView<T> span() const&& = delete;
    [[nodiscard]] ArrayView<T> view() & { return {span(), shape()}; }
    [[nodiscard]] ArrayView<const T> view() const& { return {span(), shape()}; }
    ArrayView<const T> view() const&& = delete;

private:
    using Allocator = memory::detail::ArrayAllocator<T>;
    friend struct memory::detail::ArrayAccess;
    struct ForOverwrite {};
    Array(ForOverwrite, Shape shape)
        : shape_(std::move(shape)), data_(count(shape_), Allocator(memory::resource())) {}

    static std::size_t count(const Shape& shape) {
        const auto n = element_count(shape);
        (void)memory::checked_product(n, sizeof(T));
        return n;
    }
    Shape shape_;
    std::vector<T, Allocator> data_;
};

} // namespace radix
