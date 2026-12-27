#pragma once

#include <radix/tensor/host.hpp>
#include "core/memory/array_access.hpp"
#include <radix/core/iterator.hpp>

#include <array>
#include <variant>

namespace radix::tensor::host {

template <class F> decltype(auto) storage_type(DType type, F&& f) {
    switch (type) {
        case DType::boolean:
            return f.template operator()<Mask>();
        case DType::int32:
            return f.template operator()<std::int32_t>();
        case DType::float32:
            return f.template operator()<float>();
        case DType::float64:
            return f.template operator()<double>();
        case DType::complex64:
            return f.template operator()<Complex<float>>();
        case DType::complex128:
            return f.template operator()<Complex<double>>();
        default:
            throw ShapeError("unsupported register type");
    }
}

inline HostArray allocate(DType type, const Shape& shape) {
    return storage_type(
        type, [&]<Storage T>() -> HostArray { return memory::detail::ArrayAccess::output<T>(shape); });
}

template <class Steps> IterationPlan iteration(const Block& block, const Shape& shape, Steps steps) {
    std::vector<Strides> mapped;
    mapped.reserve(block.inputs.size());
    for (std::size_t i = 0; i < block.inputs.size(); ++i) mapped.push_back(block.map_input(i, steps(i)));
    return IterationPlan(shape, std::move(mapped));
}

template <template <class> class Region, template <class...> class Group = std::variant>
using Typed = Group<Region<Mask>, Region<std::int32_t>, Region<float>, Region<double>, Region<Complex<float>>,
                    Region<Complex<double>>>;
template <class T> using Mutable = std::span<T>;
using Write = Typed<Mutable>;
using Read = Typed<VectorView>;

template <Storage T> inline constexpr auto type_index = Read(VectorView<T>{}).index();

// A mask may be a noncanonical byte in NumPy. An int32 view can be backed
// by another same-width integral type. Copy both through byte storage.
inline bool borrow(DType type, const HostView* view, std::ptrdiff_t step) {
    // A null view here denotes storage allocated by a previous block.
    // Its address isn't known at bind time, but its alignment is.
    if (step != 1) return false;
    return storage_type(
        type, [&]<Storage T> { return Scalar<T> && (!view || memory::is_aligned(view->data, alignof(T))); });
}

// Only fold a single use of a*b on the left of an add. multiply_add
// deliberately rounds twice and preserves the source operand order.
inline bool combine_product(Instruction& ins, const Instruction& next, std::size_t id) noexcept {
    if (ins.op != Operation::multiply || next.op != Operation::add || next.left != id || next.right >= id)
        return false;
    ins.op = Operation::multiply_add;
    ins.third = next.right;
    return true;
}

// A prepared plan can be executed concurrently. Only the storage
// assignment and the iteration order are shared between workers.
struct TileStep {
    Instruction instruction;
    std::size_t destination;
    std::size_t secondary = std::dynamic_extent;
};

struct TileCode {
    std::vector<TileStep> steps;
    // Single contiguous, homogeneous real output, with no conversion
    // that can fail after a caller-supplied buffer has been touched.
    bool dense = false;
    static constexpr std::size_t external = std::dynamic_extent;
    // Each register is a slot within its dtype's buffer, a borrowed input
    // or a final result. Only the first group needs scratch storage.
    std::vector<std::size_t> slot;
    std::array<std::size_t, std::variant_size_v<Read>> counts{};
};

struct TilePlan {
    IterationPlan iteration;
    TileCode code;
};

// At bind time inputs are in global register order, mapped by ids.
// An unbound invocation already has a list of views in block order.
TileCode compile_tile(const Block&, const IterationPlan&, std::span<const HostView> inputs,
                      std::span<const std::size_t> ids = {});

bool write_contiguous(const Block&, std::span<const HostView>, const TilePlan&, DType type,
                      std::span<std::byte> output, execution::Context);

std::vector<HostArray> execute_tile(const Block& block, std::span<const HostView> inputs,
                                    execution::Context ctx, const Shape& shape,
                                    const TilePlan* prepared = nullptr);

} // namespace radix::tensor::host
