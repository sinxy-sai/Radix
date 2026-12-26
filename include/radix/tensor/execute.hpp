#pragma once

#include <radix/core/expression.hpp>
#include <radix/gpu.hpp>
#include <deque>

namespace radix::tensor {

template<Scalar T>
void evaluate(const Program&, std::span<const ArrayView<const T>> inputs, ArrayView<T> output);

// Host-in/host-out interface for an explicit context. Resident graphs use
// gpu::evaluate directly and never require an intermediate download.
template<Scalar T>
[[nodiscard]] Array<T> execute(const Program& program, std::span<const ArrayView<const T>> inputs,
                               execution::Context ctx = execution::current_context()) {
    if (inputs.size() != program.inputs()) throw ShapeError("expression input count mismatch");
    execution::ScopedContext scope(ctx);
    Shape shape;
    for (const auto& input : inputs) shape = broadcast_shape(shape,input.shape());
    Array<T> result(shape);
    if (ctx.device == -1) {
        evaluate<T>(program,inputs,result.view());
        return result;
    }
    std::vector<gpu::Array> storage;
    for (const auto& input : inputs) {
        auto& a = storage.emplace_back(ctx.device,dtype_of<T>,input.shape());
        if (input.contiguous()) a.upload(std::as_bytes(std::span{input.data(),input.size()}));
        else {
            Array<T> tmp(input.shape());
            transform_into(tmp.view(), [](T x) { return x; }, input);
            a.upload(std::as_bytes(tmp.span()));
        }
    }
    gpu::evaluate(program,storage).download(std::as_writable_bytes(result.span()));
    return result;
}

namespace lowering {
struct Ref { std::size_t index; bool temporary; };
struct Step { Operation op; Ref left,right; };

template<Scalar T, class Leaves>
struct Builder {
    const Leaves& inputs;
    execution::Context ctx;
    std::deque<Array<T>> owned;
    std::vector<ArrayView<const T>> views;
    std::vector<Step> steps;

    Builder(const Leaves& leaves, execution::Context context) : inputs(leaves), ctx(context) {}

    template<class U>
    Ref input(ArrayView<U> a) {
        if constexpr (std::same_as<std::remove_const_t<U>,T>) views.emplace_back(a);
        else {
            auto& converted = owned.emplace_back(a.shape());
            transform_into(converted.view(), [](auto x) { return static_cast<T>(x); }, a);
            views.emplace_back(converted.view());
        }
        return {views.size()-1,false};
    }

    template<std::size_t I>
    Ref emit(detail::Leaf) { return input(std::get<I>(inputs)); }

    template<std::size_t I, Storage U>
    Ref emit(detail::Literal<U> literal) {
        auto& scalar = owned.emplace_back(Shape{});
        scalar.data()[0] = static_cast<T>(literal.value);
        return input(scalar.view());
    }

    template<std::size_t I, class U, class X, class Y, class Op, std::size_t A, std::size_t B>
    Ref emit(const detail::BinaryNode<U,X,Y,Op,A,B>& node) {
        if constexpr (!std::same_as<U,T>) {
            // Preserve the rounding point of a narrower child, just as
            // the Python graph does before promotion to the parent type.
            Builder<U,Leaves> child(inputs,ctx);
            child.template emit<I>(node);
            auto rounded = child.finish();
            return input(rounded.view());
        } else {
            constexpr auto op = std::same_as<Op,std::plus<>> ? Operation::add :
                                std::same_as<Op,std::minus<>> ? Operation::subtract :
                                std::same_as<Op,std::multiplies<>> ? Operation::multiply : Operation::divide;
            auto left = emit<I>(node.x);
            auto right = emit<I+A>(node.y);
            steps.push_back({op,left,right});
            return {steps.size()-1,true};
        }
    }

    Array<T> finish() {
        auto reg = [&](Ref r) { return r.index + (r.temporary ? views.size() : 0); };
        std::vector<Instruction> code;
        for (auto s : steps) code.push_back({s.op,reg(s.left),reg(s.right)});
        return execute<T>(Program(views.size(),std::move(code)),views,ctx);
    }
};
}  // namespace lowering

template<Scalar T, class Leaves, class Compute>
[[nodiscard]] Array<T> execute(const Expression<T,Leaves,Compute>& expr,
                               execution::Context ctx = execution::current_context()) {
    lowering::Builder<T,Leaves> builder(expr.inputs,ctx);
    builder.template emit<0>(expr.compute);
    return builder.finish();
}

}  // namespace radix::tensor
