#pragma once

#include <radix/core/execution.hpp>
#include <radix/core/view.hpp>
#include <array>
#include <cstdint>
#include <numeric>
#include <functional>
#include <tuple>

namespace radix {

// The last operand is the output. Adjacent axes collapse only when every
// operand permits the same linear traversal, including zero strides.
class IterationPlan {
public:
    IterationPlan(std::span<const Layout* const> inputs, const Layout& output);

    // Prevalidated broadcast maps with a fresh dense destination.
    IterationPlan(Shape shape, std::vector<Strides> inputs);

    [[nodiscard]] std::size_t blocks() const noexcept { return blocks_; }
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::ptrdiff_t step(std::size_t operand) const noexcept { return steps_[operand].back(); }
    [[nodiscard]] std::ptrdiff_t offset(std::size_t operand, std::size_t block) const noexcept;

    template<class Fn>
    void visit(execution::Context ctx, const Fn& fn) const {
        const auto teams = ctx.participants(blocks_ * width_, blocks_);
        if (!teams) return;
        if (teams == 1) {
            execution::ScopedContext scope(ctx);
            return fn(0, blocks_);
        }
        execution::parallel_for(teams, teams, [&](std::size_t i) {
            execution::ScopedContext scope(ctx);
            const auto count = blocks_ / teams, extra = blocks_ % teams;
            const auto start = count * i + std::min(i, extra);
            fn(start, start + count + (i < extra));
        });
    }

private:
    void collapse();
    Shape shape_;
    std::vector<Strides> steps_;
    std::size_t blocks_{}, width_{};
};

namespace detail {

template<class T, class U>
void check_overlap(const ArrayView<T>& out, const ArrayView<U>& in) {
    if (!out.size() || !in.size()) return;
    if constexpr (std::same_as<T, std::remove_const_t<U>>) {
        if (out.data() == in.data() && out.shape() == in.shape() && out.strides() == in.strides()) return;
    }
    const auto a = offset_range(out.shape(), out.strides()), b = offset_range(in.shape(), in.strides());
    const std::less<const void*> before;
    if (before(out.data() + a.first, in.data() + b.last + 1) &&
        before(in.data() + b.first, out.data() + a.last + 1)) {
        // Interleaved views (e.g. even/odd columns) can share a bounding
        // span but occupy disjoint residue classes in the same allocation.
        if constexpr (std::same_as<T, std::remove_const_t<U>>) {
            std::size_t period = 0;
            for (auto* layout : {&out.layout(), &in.layout()})
                for (std::size_t i = 0; i < layout->shape.size(); ++i)
                    if (layout->shape[i] > 1) period = std::gcd(period, layout->strides[i]);
            if (period > 1) {
                const auto x = reinterpret_cast<std::uintptr_t>(out.data()) / sizeof(T);
                const auto y = reinterpret_cast<std::uintptr_t>(in.data()) / sizeof(T);
                if (x % period != y % period) return;
            }
        }
        throw ShapeError("overlapping array views");
    }
}

template<Real T>
using BlockKernel = void (*)(const void*, const VectorView<T>*, std::span<T>);

template<Real T>
void map_blocks(const IterationPlan& plan, execution::Context ctx, T* output, const T* const* inputs,
                std::size_t count, BlockKernel<T> kernel, const void* fn);

template<class T, class... U>
IterationPlan plan_for(const ArrayView<T>& out, const ArrayView<U>&... inputs) {
    static_assert(sizeof...(U) > 0);
    const std::array<const Layout*, sizeof...(U)> layouts{&inputs.layout()...};
    IterationPlan plan(layouts, out.layout());
    (check_overlap(out, inputs), ...);
    return plan;
}

}  // namespace detail

// Reuse a contiguous *_into kernel over arbitrary array views. Each input
// span is either one broadcast value or the length of the output span.
template<Real T, class Fn, class... U>
void map_into(execution::Context ctx, const ArrayView<T>& out, Fn fn, const ArrayView<U>&... inputs) {
    static_assert(sizeof...(U) <= 3 && (std::same_as<T, std::remove_const_t<U>> && ...));
    auto plan = detail::plan_for(out, inputs...);
    const T* data[]{inputs.data()...};
    constexpr auto call = +[](const void* f, const VectorView<T>* src, std::span<T> dst) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (*static_cast<const Fn*>(f))(src[I]..., dst);
        }(std::index_sequence_for<U...>{});
    };
    detail::map_blocks<T>(plan, ctx, out.data(), data, sizeof...(U), call, &fn);
}

template<Real T, class Fn, class... U>
void map_into(const ArrayView<T>& out, Fn fn, const ArrayView<U>&... inputs) {
    map_into(execution::current_context(), out, fn, inputs...);
}

// Fuse a user expression without allocating intermediate arrays. The
// callable must be safe for concurrent calls when multiple workers are used.
template<Storage T, class Fn, class... U>
void transform_into(execution::Context ctx, const ArrayView<T>& out, const Fn& fn, const ArrayView<U>&... inputs) {
    const auto plan = detail::plan_for(out, inputs...);
    constexpr std::size_t count = sizeof...(U);
    plan.visit(ctx, [&](std::size_t begin, std::size_t end) {
        for (auto block = begin; block < end; ++block) {
            auto* dst = out.data() + plan.offset(count, block);
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                const auto src = std::make_tuple((inputs.data() + plan.offset(I, block))...);
                for (std::size_t i = 0; i < plan.width(); ++i) {
                    const auto index = static_cast<std::ptrdiff_t>(i);
                    dst[index * plan.step(count)] = static_cast<T>(
                        std::invoke(fn, std::get<I>(src)[index * plan.step(I)]...));
                }
            }(std::index_sequence_for<U...>{});
        }
    });
}

template<Storage T, class Fn, class... U>
void transform_into(const ArrayView<T>& out, const Fn& fn, const ArrayView<U>&... inputs) {
    transform_into(execution::current_context(), out, fn, inputs...);
}

}  // namespace radix
