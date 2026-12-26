#pragma once

#include <radix/tensor/execute.hpp>

namespace radix::tensor {
namespace lowering {

// Promotion follows the value inputs only. A condition or integer exponent
// does not widen a float32 computation.
template<Operation Op, class... U>
consteval DType computation() {
    constexpr auto meta=info(Op);
    static_assert(sizeof...(U)==meta.arity, "incorrect elementwise arity");
    constexpr std::array types{dtype_of<std::remove_const_t<U>>...};
    if constexpr (meta.rule==ResultRule::select)
        static_assert(types[0]==DType::boolean, "where requires a mask");
    if constexpr (meta.rule==ResultRule::logical)
        static_assert(((dtype_of<std::remove_const_t<U>> == DType::boolean) && ...));
    if constexpr (meta.rule==ResultRule::scale)
        static_assert(types[1]>=DType::int8 && types[1]<=DType::uint64, "expected an integer exponent");
    DType t=DType::float32;
    bool masks=true;
    for (unsigned i=meta.rule==ResultRule::select; i<(meta.rule==ResultRule::scale?1:meta.arity); ++i) {
        masks &= types[i]==DType::boolean;
        t=computation_type(t,types[i]);
    }
    if (masks && (meta.rule==ResultRule::logical || meta.rule==ResultRule::predicate ||
                  meta.rule==ResultRule::select)) return DType::float32;
    return t;
}

template<Scalar T, class U>
Array<T> pack(const ArrayView<U>& input) {
    Array<T> a(input.shape());
    transform_into(a.view(), [](auto v) -> T {
        if constexpr (std::same_as<decltype(v),Mask>) return T(v==Mask::yes ? 1 : 0);
        else if constexpr (Real<T> && Scalar<decltype(v)> && !Real<decltype(v)>)
            throw std::invalid_argument("complex input for real computation");
        else return static_cast<T>(v);
    },input);
    return a;
}

template<Storage R, Scalar T>
Array<R> unpack(Array<T> a) {
    Array<R> result(a.shape());
    transform_into(result.view(), [](T v) {
        auto component=std::real(v);
        if constexpr (std::same_as<R,Mask>) return component!=0 ? Mask::yes : Mask::no;
        else return static_cast<R>(component);
    },a.view());
    return result;
}
} // namespace lowering

// Public, typed entry for any operation in the catalogue. The low-level
// Program uses homogeneous registers; masks and exponents have typed storage
// at the array boundary, independently of the selected execution device.
template<Operation Op, class... U>
[[nodiscard]] auto apply(execution::Context ctx, const ArrayView<U>&... inputs) {
    constexpr auto meta=info(Op);
    constexpr auto code=lowering::computation<Op,U...>();
    using T=computation_t<code>;
    static_assert(meta.domain!=(Real<T> ? Domain::complex : Domain::real), "invalid operation domain");
    constexpr bool masks=((dtype_of<std::remove_const_t<U>> == DType::boolean) && ...);
    std::array arrays{lowering::pack<T>(inputs)...};
    std::vector<ArrayView<const T>> views;
    for (const auto& a:arrays) views.push_back(a.view());
    Program p(meta.arity,{{Op,0,meta.arity>=2 ? 1u : 0u,meta.arity==3 ? 2u : 0u}});
    auto result=execute<T>(p,views,ctx);
    if constexpr (meta.rule==ResultRule::predicate || meta.rule==ResultRule::logical ||
                  (meta.rule==ResultRule::select && masks))
        return lowering::unpack<Mask>(std::move(result));
    else if constexpr (meta.rule==ResultRule::exponent)
        return lowering::unpack<std::int32_t>(std::move(result));
    else if constexpr (meta.rule==ResultRule::component)
        return lowering::unpack<typename T::value_type>(std::move(result));
    else return result;
}

template<Operation Op, class... U>
[[nodiscard]] auto apply(const ArrayView<U>&... inputs) {
    return apply<Op>(execution::current_context(),inputs...);
}

} // namespace radix::tensor
