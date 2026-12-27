#pragma once

#include "elementwise.hpp"

namespace binding {

template <radix::Storage T> py::object paired_result(radix::Buffer<T> out, const py::array& shape) {
    if (shape.ndim() != 0) return array_result(std::move(out), static_cast<int>(shape.ndim()), shape.shape());
    if constexpr (std::integral<T>)
        return py::int_(out[0]);
    else if constexpr (radix::ComplexScalar<T>)
        return py::cast(out[0]);
    else
        return py::float_(static_cast<double>(out[0]));
}

// Positional dense arguments and optional scalar broadcasts use one
// kernel. Mixed precisions, unusual strides and partial out= tuples go
// through the normal expression and destination checks.
template <radix::Scalar T, radix::Storage Second, class Kernel, class Write, std::size_t... I>
py::object paired(PyObject* const* args, PyObject* out, Kernel op, Write write, std::index_sequence<I...>) {
    DenseArguments<T, sizeof...(I)> args_view;
    if (!args_view.read(args)) return {};
    if (!args_view.owner) {
        if (out) return {};
        const auto [a, b] = op(args_view.scalars[I]...);
        return py::make_tuple(a, b);
    }
    const auto& inputs = args_view.inputs;
    const auto shape = args_view.shape();
    const auto n = static_cast<std::size_t>(shape.size());
    if (!out) {
        auto run = [&] { return op(inputs[I]...); };
        auto [a, b] = n <= 32 ? run() : compute(run);
        return py::make_tuple(paired_result(std::move(a), shape), paired_result(std::move(b), shape));
    }
    if (!PyTuple_CheckExact(out) || PyTuple_GET_SIZE(out) != 2) return {};
    auto destination = [&]<class U>(int index, std::span<U>& dst) {
        auto* obj = PyTuple_GET_ITEM(out, index);
        if (!dense<U>(obj)) return false;
        auto target = py::reinterpret_borrow<Array<U>>(obj);
        if (!target.writeable() || !equal_shape(target, shape)) return false;
        dst = {target.mutable_data(), n};
        for (const auto src : inputs) {
            if constexpr (std::same_as<T, U>) {
                if (src.data() == dst.data() && src.size() == n) continue;
            }
            if (radix::memory::overlaps(src, dst)) return false;
        }
        return true;
    };
    std::span<T> a;
    std::span<Second> b;
    if (!destination(0, a) || !destination(1, b) || radix::memory::overlaps(a, b)) return {};
    if (n <= 32)
        write(inputs[I]..., a, b);
    else
        compute(write, inputs[I]..., a, b);
    return py::reinterpret_borrow<py::object>(out);
}

template <std::size_t N, bool Exponent = false, class Kernel, class Write>
void bind_pair(py::module_ m, const char* name, Kernel, Write) {
    fastcall<N, CallForm::elementwise, Kernel{}>(
        m, name, N == 2 ? "x, y, *, out=None, device=None" : "x, *, out=None, device=None",
        [](PyObject* const* args, PyObject* out) {
            const auto run = [&]<radix::Real T>() {
                using Second = std::conditional_t<Exponent, std::int32_t, T>;
                return paired<T, Second>(args, out, Kernel{}, Write{}, std::make_index_sequence<N>{});
            };
            if (auto v = run.template operator()<double>()) return v;
            return run.template operator()<float>();
        });
}

} // namespace binding
