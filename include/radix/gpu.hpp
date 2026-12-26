#pragma once

#include <radix/core/precision.hpp>
#include <radix/core/program.hpp>
#include <radix/core/reduction.hpp>
#include <memory>
#include <string>

namespace radix::gpu {

struct Device {
    std::string name, vendor;
    std::size_t bytes;
    unsigned compute_units;
    bool fp64, accurate_divide;
    std::string backend;
};

// Discovery and initialization are lazy. A CPU-only installation returns
// no devices, and an explicit request for an unavailable GPU raises.
[[nodiscard]] std::vector<Device> devices();
struct BackendStatus {
    std::string backend;
    bool built;
    std::size_t available;
    std::string reason;
};
[[nodiscard]] std::vector<BackendStatus> backend_status();
[[nodiscard]] bool supports(int device, tensor::Operation op, DType compute);
void synchronize(int device);

struct PoolInfo {
    std::size_t cached_bytes{}, limit_bytes{}, hits{}, misses{};
};
[[nodiscard]] PoolInfo pool_info(int device);
void clear_cache(int device);
void set_cache_limit(int device, std::size_t bytes);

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

[[nodiscard]] Array evaluate(const tensor::Program& program, std::span<const Array> inputs);
// Origins and strides are in elements. Source and destination allocations
// must be distinct, so even reversed or transposed copies are race-free.
void copy_into(const Array& src, const Layout& from, std::size_t start,
               Array& dst, const Layout& to, std::size_t origin);
[[nodiscard]] Array reduce(const Array& src, Reduction op, const std::optional<Axes>& axes, bool keepdims);
[[nodiscard]] Array component(const Array& a, bool phase);
// Widen components or add a zero imaginary component on the same device.
[[nodiscard]] Array cast(const Array& a, DType target);
// Explicit conversion for graph outputs and requested narrowing.
[[nodiscard]] Array convert(const Array& a, DType target);
// Both vectors must have matching storage. Returns one host scalar.
void dot(const Array& a, const Array& b, std::span<std::byte> dst);
[[nodiscard]] Array matmul(const Array& a, const Array& b);
// Compensated partials on device, with final rounding and exceptional
// replay on the host. Destination is host memory in the input precision.
void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);

}  // namespace radix::gpu
