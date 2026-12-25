#pragma once

#include <radix/core/iterator.hpp>
#include <optional>

namespace radix {

using Axes = std::vector<std::ptrdiff_t>;
enum class Reduction { sum, mean, product, minimum, maximum, norm };

class ReductionPlan {
public:
    // nullopt reduces all axes, an explicit empty vector reduces none.
    ReductionPlan(const Layout& src, const std::optional<Axes>& axes, bool keepdims);
    [[nodiscard]] const Layout& input() const noexcept { return input_; }
    [[nodiscard]] const Shape& shape() const noexcept { return output_; }
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t length() const noexcept { return length_; }
    [[nodiscard]] std::ptrdiff_t base(std::size_t row) const noexcept;
    [[nodiscard]] std::ptrdiff_t offset(std::size_t index) const noexcept;
    [[nodiscard]] bool contiguous() const noexcept { return inner_.shape.empty() ||
        (inner_.shape.size() == 1 && inner_.strides[0] == 1); }
    [[nodiscard]] const Layout& outer() const noexcept { return outer_; }
    [[nodiscard]] const Layout& inner() const noexcept { return inner_; }

    template<class Fn>
    void visit(std::size_t bytes, const Fn& fn) const {
        const auto ctx = execution::current_context();
        const auto workers = ctx.schedule(rows_ * std::max<std::size_t>(1, length_), rows_, bytes,
                                          execution::Work::reduction).workers;
        execution::parallel_for(workers, workers, [&](std::size_t worker) {
            execution::ScopedContext scope(ctx);
            const auto part = rows_ / workers, rest = rows_ % workers;
            const auto begin = worker * part + std::min(worker, rest);
            for (auto row = begin; row < begin + part + (worker < rest); ++row) fn(row);
        });
    }

private:
    Shape output_;
    Layout input_, outer_, inner_;
    std::size_t rows_, length_;
};

// Deterministic, left-to-right custom fold. The callable may be invoked
// concurrently on independent slices. Empty slices produce the initial value.
template<Storage R, class T, class Fn>
void fold_into(ArrayView<R> dst, ArrayView<T> src, const std::optional<Axes>& axes,
               bool keepdims, R initial, const Fn& fn) {
    ReductionPlan plan(src.layout(), axes, keepdims);
    if (dst.shape() != plan.shape() || !dst.contiguous()) throw ShapeError("incorrect fold output layout");
    detail::check_overlap(dst, src);
    plan.visit(sizeof(T), [&](std::size_t row) {
        R value = initial;
        const auto base = plan.base(row);
        for (std::size_t i = 0; i < plan.length(); ++i)
            value = fn(value, src.data()[base + plan.offset(i)]);
        dst.data()[row] = value;
    });
}

}  // namespace radix
