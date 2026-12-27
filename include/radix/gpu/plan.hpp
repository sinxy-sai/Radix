#pragma once

#include <radix/gpu/array.hpp>
#include <radix/core/program.hpp>
#include <radix/core/reduction.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace radix::gpu {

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
namespace detail {
struct PreparedLaunch;
}
// Retain concrete views and all layout-dependent decisions. The first
// launch prepares the immutable parameters. Unbound outputs receive
// fresh storage on every invocation.
class BoundPlan {
public:
    BoundPlan(std::shared_ptr<const tensor::Executable>, std::vector<std::optional<View>> inputs,
              std::vector<std::optional<View>> outputs, std::vector<Shape> upload_shapes = {},
              std::vector<bool> to_host = {});
    [[nodiscard]] const Binding& description() const noexcept { return binding_; }
    [[nodiscard]] const Shape& output_shape(std::size_t i) const {
        return exe_->schedule().shapes.at(exe_->program().outputs().at(i));
    }
    [[nodiscard]] DType output_type(std::size_t i) const {
        return exe_->program().types().at(exe_->program().outputs().at(i));
    }
    // Each returned view describes the logical result, including the
    // origin and strides of a user-supplied destination.
    // Omit inputs to reuse a fully resident binding. For mixed storage
    // pass the complete input list, including all newly uploaded views.
    [[nodiscard]] std::vector<View> run(std::span<const View> inputs = {}) const;
    // Disjoint host slots receive exactly the finalized bytes and have no device output.
    [[nodiscard]] std::vector<std::optional<View>>
    run_mixed(std::span<const View> inputs, std::span<const std::span<std::byte>> host) const;

private:
    std::shared_ptr<const tensor::Executable> exe_;
    std::vector<std::optional<View>> inputs_, outputs_;
    Binding binding_;
    std::shared_ptr<detail::PreparedLaunch[]> launches_;
};
void evaluate_into(const tensor::Executable&, std::span<const View> inputs, std::span<const View> outputs);

void evaluate_into(const tensor::TypedProgram&, std::span<const View> inputs, std::span<const View> outputs);
[[nodiscard]] Array evaluate(const tensor::Program& program, std::span<const Array> inputs);

[[nodiscard]] WorkPlan plan_sum(const View&, const ReductionPlan&, const View* out = nullptr);
// A frontend can request a lossless promotion of both operands before the dot.
[[nodiscard]] WorkPlan plan_dot(const View&, const View&, bool conjugate = false,
                                std::optional<DType> compute = {});
[[nodiscard]] WorkPlan plan_matmul(const View&, const View&, const View* out = nullptr);

} // namespace radix::gpu
