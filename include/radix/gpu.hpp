#pragma once

#include <radix/tensor.hpp>
#include <memory>
#include <string>

namespace radix::gpu {

struct Device {
    std::string name, vendor;
    std::size_t bytes;
    unsigned compute_units;
    bool fp64, accurate_divide;
};

// Discovery and initialization are lazy. A CPU-only installation returns
// no devices, and an explicit request for an unavailable GPU raises.
[[nodiscard]] std::vector<Device> devices();
void synchronize(int device);

struct Allocation;
class Array {
public:
    Array(int device, DType type, Shape shape);
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] DType dtype() const noexcept { return type_; }
    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    void upload(std::span<const std::byte> data);
    void download(std::span<std::byte> data) const;
private:
    friend struct Access;
    int device_;
    DType type_;
    Shape shape_;
    std::size_t bytes_;
    std::shared_ptr<Allocation> memory_;
};

[[nodiscard]] Array evaluate(const tensor::Program& program, std::span<const Array> inputs);
// Parallel FP64 partials on device, with final rounding and exceptional
// replay on the host. Destination is host memory in the input precision.
void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);

}  // namespace radix::gpu
