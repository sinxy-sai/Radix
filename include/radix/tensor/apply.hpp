#pragma once

#include <radix/tensor/execute.hpp>

namespace radix::tensor {
namespace lowering {
template <DType Type>
using register_t =
    std::conditional_t<Type == DType::boolean, Mask,
                       std::conditional_t<Type == DType::int32, std::int32_t, computation_t<Type>>>;

// Only the storage boundary converts unsupported input types. In particular,
// scale operands are bounded while still integers, before any narrowing.
template <DType Type, class U> auto argument(const ArrayView<U>& input) {
    using T = register_t<Type>;
    if constexpr (std::same_as<T, std::remove_const_t<U>> && Type != DType::int32) {
        return input;
    } else {
        Array<T> result(input.shape());
        transform_into(
            result.view(),
            [](auto x) -> T {
                if constexpr (std::same_as<T, Mask>)
                    return x;
                else if constexpr (std::same_as<T, std::int32_t>) {
                    if (std::cmp_greater(x, 4096)) return 4096;
                    if (std::cmp_less(x, -4096)) return -4096;
                    return static_cast<T>(x);
                } else if constexpr (std::same_as<decltype(x), Mask>)
                    return T(x == Mask::yes);
                else
                    return static_cast<T>(x);
            },
            input);
        return result;
    }
}

template <class U> HostView as_host(const ArrayView<U>& input) {
    return HostView(input);
}
template <Storage T> HostView as_host(const Array<T>& a) {
    return HostView(a.view());
}
} // namespace lowering

template <Operation Op, class... U>
[[nodiscard]] auto apply(execution::Context ctx, const ArrayView<U>&... inputs) {
    constexpr std::array types{dtype_of<std::remove_const_t<U>>...};
    constexpr auto sig = resolve(Op, types);
    using R = lowering::register_t<sig.result>;
    auto packed = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::tuple{lowering::argument<sig.operands[I]>(inputs)...};
    }(std::index_sequence_for<U...>{});
    auto views = std::apply([](auto&... a) { return std::array{lowering::as_host(a)...}; }, packed);
    TypedProgram p(std::vector<DType>(sig.operands.begin(), sig.operands.begin() + sizeof...(U)));
    p.output(p.append({Op, 0, sizeof...(U) >= 2 ? 1u : 0u, sizeof...(U) == 3 ? 2u : 0u}, sig.compute));
    auto result = execute(p, views, ctx);
    return std::get<Array<R>>(std::move(result.front()));
}

template <Operation Op, class... U> [[nodiscard]] auto apply(const ArrayView<U>&... inputs) {
    return apply<Op>(execution::current_context(), inputs...);
}

} // namespace radix::tensor
