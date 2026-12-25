#pragma once

#include <radix/core/allocator.hpp>
#include <radix/core/view.hpp>
#include <memory_resource>
#include <utility>

namespace radix {

// Owning C-order array. Copying an Array makes an independent allocation.
template<Storage T>
class Array {
public:
    explicit Array(Shape shape, std::pmr::memory_resource& resource = memory::resource())
        : shape_(std::move(shape)), data_(count(shape_), &resource) {}
    Array(const Array& other) : shape_(other.shape_), data_(other.data_, other.data_.get_allocator()) {}
    Array(Array&& other) : shape_{0}, data_(std::move(other.data_)) { shape_.swap(other.shape_); }
    Array& operator=(const Array& other) {
        if (this == &other) return *this;
        auto next = other.shape_;
        data_ = other.data_;
        shape_.swap(next);
        return *this;
    }
    Array& operator=(Array&& other) {
        if (this == &other) return *this;
        Shape empty{0};
        data_ = std::move(other.data_);
        shape_ = std::move(other.shape_);
        other.shape_ = std::move(empty);
        other.data_.clear();
        return *this;
    }

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }
    [[nodiscard]] std::span<T> span() & noexcept { return data_; }
    [[nodiscard]] VectorView<T> span() const & noexcept { return data_; }
    VectorView<T> span() const && = delete;
    [[nodiscard]] ArrayView<T> view() & { return {span(), shape_}; }
    [[nodiscard]] ArrayView<const T> view() const & { return {span(), shape_}; }
    ArrayView<const T> view() const && = delete;

private:
    static std::size_t count(const Shape& shape) {
        const auto n = element_count(shape);
        (void)memory::checked_product(n, sizeof(T));
        return n;
    }
    Shape shape_;
    std::pmr::vector<T> data_;
};

}  // namespace radix
