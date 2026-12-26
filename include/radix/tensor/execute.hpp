#pragma once

#include <radix/core/expression.hpp>
#include <radix/gpu.hpp>
#include <deque>
#include <variant>

namespace radix::tensor {

// Non-owning, typed input with a signed element layout. The host executor
// produces independently owned arrays, so all output writes can be delayed.
struct HostView {
    DType type;
    const std::byte* data;
    Layout layout;

    template<class T>
    explicit HostView(ArrayView<T> v)
        : type(dtype_of<std::remove_const_t<T>>), data(reinterpret_cast<const std::byte*>(v.data())),
          layout(v.layout()) {}
};

using HostArray = std::variant<Array<Mask>,Array<std::int32_t>,Array<float>,Array<double>,
                               Array<Complex<float>>,Array<Complex<double>>>;
[[nodiscard]] std::vector<HostArray> execute(const Executable&, std::span<const HostView>,
                                            execution::Context = execution::current_context());
[[nodiscard]] std::vector<HostArray> execute(const TypedProgram&, std::span<const HostView>,
                                            execution::Context = execution::current_context());

template<Scalar T>
void evaluate(const Program&, std::span<const ArrayView<const T>> inputs, ArrayView<T> output);

// Host-in/host-out interface for an explicit context. Resident graphs use
// gpu::evaluate directly and never require an intermediate download.
template<Scalar T>
[[nodiscard]] Array<T> execute(const Program& program, std::span<const ArrayView<const T>> inputs,
                               execution::Context ctx = execution::current_context()) {
    std::vector<HostView> views;
    for (const auto& v : inputs) views.emplace_back(v);
    auto result = execute(program.typed(dtype_of<T>),views,ctx);
    return std::get<Array<T>>(std::move(result.front()));
}

namespace lowering {
struct Ref { std::size_t index; bool temporary; };
struct Step { Operation op; Ref left,right; DType compute; };

template<Scalar T, class Leaves>
struct Builder {
    const Leaves& inputs;
    execution::Context ctx;
    std::deque<HostArray> owned;
    std::vector<HostView> views;
    std::vector<Step> steps;

    Builder(const Leaves& leaves, execution::Context context) : inputs(leaves), ctx(context) {}

    template<Scalar U>
    Array<U>& storage(const Shape& shape) {
        owned.emplace_back(std::in_place_type<Array<U>>,shape);
        return std::get<Array<U>>(owned.back());
    }

    template<std::size_t I, Scalar U>
    Ref emit(detail::Leaf) {
        const auto& a = std::get<I>(inputs);
        if constexpr (std::same_as<typename std::remove_cvref_t<decltype(a)>::value_type,U>)
            views.emplace_back(a);
        else {
            auto& converted = storage<U>(a.shape());
            transform_into(converted.view(), [](auto x) { return static_cast<U>(x); }, a);
            views.emplace_back(converted.view());
        }
        return {views.size()-1,false};
    }

    template<std::size_t I, Scalar U, Storage V>
    Ref emit(detail::Literal<V> literal) {
        auto& scalar = storage<U>({});
        scalar.data()[0] = static_cast<U>(literal.value);
        views.emplace_back(scalar.view());
        return {views.size()-1,false};
    }

    template<std::size_t I, Scalar Required, class U, class X, class Y, class Op, std::size_t A, std::size_t B>
    Ref emit(const detail::BinaryNode<U,X,Y,Op,A,B>& node) {
        constexpr auto op = std::same_as<Op,std::plus<>> ? Operation::add :
                            std::same_as<Op,std::minus<>> ? Operation::subtract :
                            std::same_as<Op,std::multiplies<>> ? Operation::multiply : Operation::divide;
        const auto left = emit<I,U>(node.x);
        const auto right = emit<I+A,U>(node.y);
        steps.push_back({op,left,right,dtype_of<U>});
        if constexpr (!std::same_as<U,Required>)
            steps.push_back({Operation::cast,{steps.size()-1,true},{},dtype_of<Required>});
        return {steps.size()-1,true};
    }

    Array<T> finish(Ref result) {
        auto reg = [&](Ref r) { return r.index + (r.temporary ? views.size() : 0); };
        std::vector<DType> types;
        for (const auto& v : views) types.push_back(v.type);
        TypedProgram p(std::move(types));
        for (auto s : steps) p.append({s.op,reg(s.left),reg(s.right)},s.compute);
        p.output(reg(result));
        auto arrays = execute(p,views,ctx);
        return std::get<Array<T>>(std::move(arrays.front()));
    }
};
}  // namespace lowering

template<Scalar T, class Leaves, class Compute>
[[nodiscard]] Array<T> execute(const Expression<T,Leaves,Compute>& expr,
                               execution::Context ctx = execution::current_context()) {
    lowering::Builder<T,Leaves> builder(expr.inputs,ctx);
    return builder.finish(builder.template emit<0,T>(expr.compute));
}

}  // namespace radix::tensor
