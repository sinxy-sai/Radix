#pragma once

#include <radix/tensor/execute.hpp>

namespace radix::tensor {
namespace lowering {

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
    constexpr std::array types{dtype_of<std::remove_const_t<U>>...};
    constexpr auto sig=resolve(Op,types);
    using T=computation_t<sig.compute==DType::boolean ? DType::float32 : sig.compute>;
    std::array arrays{lowering::pack<T>(inputs)...};
    std::vector<ArrayView<const T>> views;
    for (const auto& a:arrays) views.push_back(a.view());
    Program p(meta.arity,{{Op,0,meta.arity>=2 ? 1u : 0u,meta.arity==3 ? 2u : 0u}});
    auto result=execute<T>(p,views,ctx);
    if constexpr (sig.result==DType::boolean)
        return lowering::unpack<Mask>(std::move(result));
    else if constexpr (sig.result==DType::int32)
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
