#pragma once

#include <radix/core/array.hpp>
#include <radix/core/iterator.hpp>
#include <radix/core/precision.hpp>
#include <utility>

namespace radix {

// Capture view metadata and scalar literals by value. Array storage remains
// borrowed. A complete expression is evaluated by a single iteration plan.
template<Storage T, class Leaves, class Compute>
class Expression {
public:
    using value_type = T;
    Leaves inputs;
    Compute compute;

    [[nodiscard]] Shape shape() const {
        Shape result;
        std::apply([&](const auto&... v) { ((result = broadcast_shape(result, v.shape())), ...); }, inputs);
        return result;
    }

    void eval_into(ArrayView<T> output) const {
        std::apply([&](const auto&... v) {
            transform_into(output, [&](auto... args) { return compute(std::tie(args...)); }, v...);
        }, inputs);
    }

    [[nodiscard]] Array<T> eval() const {
        Array<T> result(shape());
        eval_into(result.view());
        return result;
    }

    operator Array<T>() const { return eval(); }
};

namespace detail {

template<class T> struct IsOperand : std::false_type {};
template<Storage T> struct IsOperand<Array<T>> : std::true_type {};
template<class T> struct IsOperand<ArrayView<T>> : std::true_type {};
template<class T, class L, class F> struct IsOperand<Expression<T,L,F>> : std::true_type {};
template<class A> concept Operand = IsOperand<std::remove_cvref_t<A>>::value;

template<class T>
auto operand(const ArrayView<T>& a) {
    auto leaves = std::make_tuple(a);
    auto fn = [](const auto& args) { return std::get<0>(args); };
    return Expression<std::remove_const_t<T>, decltype(leaves), decltype(fn)>{std::move(leaves), fn};
}

template<Storage T> auto operand(const Array<T>& a) { return operand(a.view()); }
template<Storage T> auto operand(Array<T>&&) = delete;
template<Storage T> auto operand(const Array<T>&&) = delete;
template<class T, class L, class F> auto operand(Expression<T,L,F> e) { return e; }
template<Storage T> auto operand(T a) {
    auto fn = [a](const auto&) { return a; };
    return Expression<T, std::tuple<>, decltype(fn)>{{}, fn};
}

template<std::size_t Start, class Tuple, std::size_t... I>
inline auto segment(const Tuple& t, std::index_sequence<I...>) {
    return std::tie(std::get<Start + I>(t)...);
}

template<class A, class B, class Op>
auto compose(A a, B b, Op op) {
    using T = promote_t<typename A::value_type, typename B::value_type>;
    constexpr auto na = std::tuple_size_v<decltype(a.inputs)>;
    constexpr auto nb = std::tuple_size_v<decltype(b.inputs)>;
    auto leaves = std::tuple_cat(std::move(a.inputs), std::move(b.inputs));
    auto calculate = [x = a.compute, y = b.compute, op](const auto& args) -> T {
        const T left = static_cast<T>(x(segment<0>(args, std::make_index_sequence<na>{})));
        const T right = static_cast<T>(y(segment<na>(args, std::make_index_sequence<nb>{})));
        // Materialize a rounded product even for a consumer that enables contraction.
        if constexpr (Real<T> && std::same_as<Op, std::multiplies<>>) {
            volatile T product = left * right;
            return product;
        } else return op(left, right);
    };
    return Expression<T, decltype(leaves), decltype(calculate)>{std::move(leaves), calculate};
}

template<class A, class B>
concept Operands = (Operand<A> || Operand<B>) &&
    (Operand<A> || Storage<std::remove_cvref_t<A>>) && (Operand<B> || Storage<std::remove_cvref_t<B>>);

}  // namespace detail

#define RADIX_EXPRESSION_OPERATOR(symbol, op)                                                 \
    template<class A, class B> requires detail::Operands<A,B>                                  \
    auto operator symbol(A&& a, B&& b) {                                                      \
        return detail::compose(detail::operand(std::forward<A>(a)),                            \
                               detail::operand(std::forward<B>(b)), std::op<>{});              \
    }
RADIX_EXPRESSION_OPERATOR(+, plus)
RADIX_EXPRESSION_OPERATOR(-, minus)
RADIX_EXPRESSION_OPERATOR(*, multiplies)
RADIX_EXPRESSION_OPERATOR(/, divides)
#undef RADIX_EXPRESSION_OPERATOR

}  // namespace radix
