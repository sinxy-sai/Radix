#pragma once

#include <radix/core/array.hpp>
#include <radix/core/execution.hpp>
#include <radix/core/program.hpp>
#include <memory>
#include <span>
#include <variant>
#include <vector>

namespace radix::tensor {

// Non-owning, typed input with a signed element layout. The host executor
// produces independently owned arrays, so all output writes can be delayed.
struct HostView {
    DType type;
    const std::byte* data;
    Layout layout;

    template <class T>
    explicit HostView(const ArrayView<T>& v)
        : type(dtype_of<std::remove_const_t<T>>), data(reinterpret_cast<const std::byte*>(v.data())),
          layout(v.layout()) {}
};

using HostArray = std::variant<Array<Mask>, Array<std::int32_t>, Array<float>, Array<double>,
                               Array<Complex<float>>, Array<Complex<double>>>;
[[nodiscard]] std::vector<HostArray> execute(const Executable&, std::span<const HostView>,
                                             execution::Context = execution::current_context());
[[nodiscard]] std::vector<HostArray> execute(const TypedProgram&, std::span<const HostView>,
                                             execution::Context = execution::current_context());

// A reusable CPU binding. Layouts are copied, element storage is borrowed
// and must remain valid. Calls use the current values and independent
// working storage so read-only inputs can be shared by concurrent runs.
class HostPlan {
public:
    HostPlan(std::shared_ptr<const Executable> executable, std::span<const HostView> inputs);
    [[nodiscard]] std::span<const HostView> inputs() const& noexcept;
    std::span<const HostView> inputs() const&& = delete;
    [[nodiscard]] std::vector<HostArray> run(execution::Context = execution::current_context()) const;

    // Write the only result in C order. Type and length must match.
    // Partially overlapping input storage is read before it is overwritten.
    template <Storage T>
    void run_into(std::span<T> output, execution::Context ctx = execution::current_context()) const {
        assign(dtype_of<T>, std::as_writable_bytes(output), ctx);
    }

private:
    void assign(DType, std::span<std::byte>, execution::Context) const;
    struct State;
    std::shared_ptr<const State> state_;
};

} // namespace radix::tensor
