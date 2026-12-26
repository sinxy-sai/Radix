#pragma once

#include <radix/core/precision.hpp>
#include <radix/core/program.hpp>
#include <radix/core/reduction.hpp>
#include <memory>
#include <optional>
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
struct Capability {
    bool supported;
    std::string_view reason, implementation;
    std::string_view result = "device", review = "none";
};
[[nodiscard]] Capability capability(int device, tensor::Operation op, DType compute);
[[nodiscard]] Capability capability(int device, std::string_view name, DType compute);
// Eligible route before a possible driver rejection of the embedded PTX.
[[nodiscard]] std::string_view route(int device, std::string_view name, DType compute, bool flat);
struct Statistics {
    std::size_t launches{}, static_launches{}, compilations{}, synchronizations{};
    std::size_t copies{}, read_bytes{}, written_bytes{}, host_reviews{}, replayed{};
    bool cuda_static{};
};
[[nodiscard]] Statistics statistics(int device);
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

[[nodiscard]] tensor::Limits limits(int device);
[[nodiscard]] tensor::ExecutionPlan execution_plan(int device, const tensor::TypedProgram&);
// Baseline storage and reads exclude inputs, final output and data-dependent
// retry passes. Inspecting a plan never submits a kernel.
struct WorkPlan {
    Shape shape;
    std::size_t temporary_bytes{}, read_bytes{}, groups{};
    bool staged{}, rows{};
    std::string_view route = "empty";
};
struct BoundBlock {
    WorkPlan work;
    std::vector<Layout> inputs;
    std::optional<ReductionPlan> reduction;
};
struct Binding {
    std::vector<std::size_t> staged, final;
    std::vector<std::size_t> host_index, last_use;
    std::size_t peak_intermediates{};
    std::vector<BoundBlock> blocks;
    tensor::StoragePlan storage;
    std::vector<bool> host; // finalized directly in a host result buffer
    std::size_t upload_bytes{}, download_bytes{}, writeback_bytes{};
    std::size_t temporary_bytes{}, read_bytes{};
};
[[nodiscard]] tensor::Executable compile(int device, const tensor::TypedProgram&, std::vector<Shape> inputs);
// An absent binding stands for fresh, contiguous storage. This also permits a
// dry run with host inputs before any transfer or allocation on the device.
[[nodiscard]] Binding bind(const tensor::Executable&, std::span<const std::optional<View>> inputs,
                           std::span<const std::optional<View>> outputs);
// Retain concrete views and all layout-dependent decisions. Unbound
// outputs receive fresh storage on every invocation.
class BoundPlan {
public:
    BoundPlan(std::shared_ptr<const tensor::Executable>, std::vector<std::optional<View>> inputs,
              std::vector<std::optional<View>> outputs, std::vector<Shape> upload_shapes={},
              std::vector<bool> to_host={});
    [[nodiscard]] const Binding& description() const noexcept { return binding_; }
    [[nodiscard]] const Shape& output_shape(std::size_t i) const {
        return exe_->schedule().shapes.at(exe_->program().outputs().at(i));
    }
    [[nodiscard]] DType output_type(std::size_t i) const {
        return exe_->program().types().at(exe_->program().outputs().at(i));
    }
    // Each returned view describes the logical result, including the
    // origin and strides of a user-supplied destination.
    [[nodiscard]] std::vector<View> run(std::span<const View> inputs) const;
    // Host slots receive exactly the finalized bytes and have no device output.
    [[nodiscard]] std::vector<std::optional<View>> run_mixed(std::span<const View> inputs,
        std::span<const std::span<std::byte>> host) const;
private:
    std::shared_ptr<const tensor::Executable> exe_;
    std::vector<std::optional<View>> inputs_, outputs_;
    Binding binding_;
};
void evaluate_into(const tensor::Executable&, std::span<const View> inputs, std::span<const View> outputs);
[[nodiscard]] WorkPlan plan_sum(const View&, const ReductionPlan&, const View* out=nullptr);
// A frontend can request a lossless promotion of both operands before the dot.
[[nodiscard]] WorkPlan plan_dot(const View&, const View&, bool conjugate=false,
                                std::optional<DType> compute={});
[[nodiscard]] WorkPlan plan_matmul(const View&, const View&, const View* out=nullptr);
void evaluate_into(const tensor::TypedProgram&, std::span<const View> inputs, std::span<const View> outputs);
void copy_into(const View& src, const View& dst);
[[nodiscard]] Array reduce_mask(const View&, const std::optional<Axes>& axes, bool keep, bool every);
[[nodiscard]] Array evaluate(const tensor::Program& program, std::span<const Array> inputs);
// Origins and strides are in elements. Source and destination allocations
// must be distinct, so even reversed or transposed copies are race-free.
void copy_into(const Array& src, const Layout& from, std::size_t start,
               Array& dst, const Layout& to, std::size_t origin);
void reduce_into(const View& src, Reduction op, const std::optional<Axes>& axes, bool keepdims, const View& dst);
[[nodiscard]] Array reduce(const View& src, Reduction op, const std::optional<Axes>& axes, bool keepdims);
[[nodiscard]] Array reduce(const Array& src, Reduction op, const std::optional<Axes>& axes, bool keepdims);
// Widen components or add a zero imaginary component on the same device.
[[nodiscard]] Array cast(const View& a, DType target);
// Explicit conversion for graph outputs and requested narrowing.
[[nodiscard]] Array convert(const View& a, DType target);
// Both vectors must have matching storage. Returns one host scalar.
void dot(const View& a, const View& b, std::span<std::byte> dst, bool conjugate=false);
void matmul_into(const View& a, const View& b, const View& result);
void dot(const Array& a, const Array& b, std::span<std::byte> dst);
[[nodiscard]] Array matmul(const Array& a, const Array& b);
// Compensated partials on device, with final rounding and exceptional
// replay on the host. Destination is host memory in the input precision.
void sum(const View& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);
void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);

}  // namespace radix::gpu
