#pragma once

#include <radix/core/precision.hpp>
#include <radix/core/strides.hpp>
#include <memory>
#include <span>

namespace radix::gpu {

class Array {
public:
    Array(int device, DType type, Shape shape);
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] DType dtype() const noexcept { return type_; }
    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] Array reshape(Shape shape) const;
    void upload(std::span<const std::byte> data);
    void download(std::span<std::byte> data) const;

private:
    friend struct Access;
    int device_;
    DType type_;
    Shape shape_;
    std::size_t bytes_;
    std::shared_ptr<void> memory_;
};

// Retains the underlying allocation. Origins and signed strides use elements.
class View {
public:
    explicit View(Array storage);
    View(Array storage, Layout layout, std::size_t origin, bool writable);
    [[nodiscard]] const Array& storage() const noexcept { return storage_; }
    [[nodiscard]] int device() const noexcept { return storage_.device(); }
    [[nodiscard]] DType dtype() const noexcept { return storage_.dtype(); }
    [[nodiscard]] const Layout& layout() const noexcept { return layout_; }
    [[nodiscard]] const Shape& shape() const noexcept { return layout_.shape; }
    [[nodiscard]] std::size_t origin() const noexcept { return origin_; }
    [[nodiscard]] bool writable() const noexcept { return writable_; }
    [[nodiscard]] bool overlaps(const View& other) const;
    [[nodiscard]] bool identical(const View& other) const;

private:
    Array storage_;
    Layout layout_;
    std::size_t origin_;
    bool writable_;
};

// Overlapping copies read through a temporary. Both views must have
// identical shape and dtype and reside on the same device.
void copy_into(const View& src, const View& dst);

// Widen components or add a zero imaginary component on the same device.
[[nodiscard]] Array cast(const View& a, DType target);
// Explicit conversion for graph outputs and requested narrowing.
[[nodiscard]] Array convert(const View& a, DType target);

} // namespace radix::gpu
