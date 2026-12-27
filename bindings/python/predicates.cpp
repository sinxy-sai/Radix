#include "arithmetic/predicates.hpp"
#include "elementwise.hpp"
#include <radix/arithmetic/predicates.hpp>

namespace {
using namespace radix;
using namespace binding;
using Op = tensor::Operation;
using arithmetic::detail::MaskInput;
using arithmetic::detail::MaskOutput;

MaskInput mask_data(const binding::Array<bool>& mask) {
    return std::as_bytes(values(mask));
}

template <bool InPlace, class Write>
py::object mask_result(const py::array& shape, PyObject* out, MaskInput x, MaskInput y, Write write) {
    const auto n = static_cast<std::size_t>(shape.size());
    MaskOutput dst;
    Buffer<Mask> storage;
    if (out) {
        if (!dense<bool>(out)) return {};
        auto target = py::reinterpret_borrow<binding::Array<bool>>(out);
        if (!target.writeable() || !equal_shape(shape, target)) return {};
        dst = std::as_writable_bytes(std::span{target.mutable_data(), n});
        for (auto src : {x, y})
            if (memory::overlaps(src, dst) && (!InPlace || src.data() != dst.data() || src.size() != n))
                return {};
    } else {
        storage = memory::detail::BufferAccess::output<Mask>(n);
        dst = std::as_writable_bytes(storage.span());
    }
    if (n <= 8192)
        write(dst);
    else
        compute(write, dst);
    if (out) return py::reinterpret_borrow<py::object>(out);
    if (!shape.ndim()) return py::bool_(storage[0] == Mask::yes);
    return array_result(std::move(storage), static_cast<int>(shape.ndim()), shape.shape());
}

template <Real T, Op op> py::object compare(PyObject* const* args, PyObject* out) {
    constexpr auto count = tensor::arity(op);
    DenseArguments<T, count> inputs;
    if (!inputs.read(args) || !inputs.owner) return {};
    const auto x = inputs.inputs[0], y = inputs.inputs[count - 1];
    return mask_result<false>(inputs.shape(), out, std::as_bytes(x), std::as_bytes(y),
                              [&](MaskOutput dst) { arithmetic::detail::compare(op, x, y, dst); });
}

template <Op op> py::object logical(PyObject* const* args, PyObject* out) {
    constexpr auto last = tensor::arity(op) - 1;
    if (!dense<bool>(args[0]) || !dense<bool>(args[last])) return {};
    const auto a = py::reinterpret_borrow<binding::Array<bool>>(args[0]);
    const auto b = py::reinterpret_borrow<binding::Array<bool>>(args[last]);
    if (!equal_shape(a, b)) return {};
    const auto x = mask_data(a), y = mask_data(b);
    return mask_result<true>(a, out, x, y,
                             [&](MaskOutput dst) { arithmetic::detail::logical(op, x, y, dst); });
}

template <Real T> py::object where(PyObject* const* args, PyObject* out) {
    if (!dense<bool>(args[0])) return {};
    const auto condition = py::reinterpret_borrow<binding::Array<bool>>(args[0]);
    DenseArguments<T, 2> inputs;
    if (!inputs.read(args + 1) || (inputs.owner && !equal_shape(condition, inputs.shape()))) return {};
    const auto mask = mask_data(condition);
    const auto n = mask.size();
    Buffer<T> storage;
    std::span<T> dst;
    if (out) {
        if (!dense<T>(out)) return {};
        auto target = py::reinterpret_borrow<binding::Array<T>>(out);
        if (!target.writeable() || !equal_shape(condition, target)) return {};
        dst = {target.mutable_data(), n};
        if (memory::overlaps(mask, dst)) return {};
        for (auto src : inputs.inputs)
            if (memory::overlaps(src, dst) && (src.data() != dst.data() || src.size() != n)) return {};
    } else {
        storage = memory::detail::BufferAccess::output<T>(n);
        dst = storage.span();
    }
    auto run = [&] { arithmetic::detail::select(mask, inputs.inputs[0], inputs.inputs[1], dst); };
    if (n <= 8192)
        run();
    else
        compute(run);
    if (out) return py::reinterpret_borrow<py::object>(out);
    if (!condition.ndim()) return py::float_(storage[0]);
    return array_result(std::move(storage), static_cast<int>(condition.ndim()), condition.shape());
}

template <Op op, class Test> void bind_predicate(py::module_ m, Test) {
    constexpr auto arity = tensor::arity(op);
    constexpr auto name = tensor::info(op).name.data();
    constexpr auto parameters = arity == 1 ? "x, *, out=None, device=None" : "x, y, *, out=None, device=None";
    if constexpr (tensor::info(op).rule == tensor::ResultRule::logical) {
        fastcall<arity>(m, name, parameters, [](PyObject* const* args, PyObject* out) -> py::object {
            if (!out && PyBool_Check(args[0]) && PyBool_Check(args[arity - 1])) {
                if constexpr (arity == 1)
                    return py::bool_(Test{}(args[0] == Py_True));
                else
                    return py::bool_(Test{}(args[0] == Py_True, args[1] == Py_True));
            }
            return logical<op>(args, out);
        });
    } else {
        fastcall<arity, CallForm::elementwise, Test{}>(
            m, name, parameters, [](PyObject* const* args, PyObject* out) -> py::object {
                double x, y;
                if (!out && real_value(args[0], x)) {
                    if constexpr (arity == 1)
                        return py::bool_(Test{}(x));
                    else if (real_value(args[1], y))
                        return py::bool_(Test{}(x, y));
                }
                if (auto v = compare<double, op>(args, out)) return v;
                return compare<float, op>(args, out);
            });
    }
}
} // namespace

void bind_predicates(py::module_ m) {
#define RADIX_PREDICATE(name)                                                                                \
    bind_predicate<Op::name>(m, [](auto... x) noexcept { return arithmetic::name(x...); })
    RADIX_PREDICATE(isfinite);
    RADIX_PREDICATE(isinf);
    RADIX_PREDICATE(isnan);
    RADIX_PREDICATE(signbit);
    RADIX_PREDICATE(equal);
    RADIX_PREDICATE(not_equal);
    RADIX_PREDICATE(less);
    RADIX_PREDICATE(less_equal);
    RADIX_PREDICATE(greater);
    RADIX_PREDICATE(greater_equal);
    RADIX_PREDICATE(logical_and);
    RADIX_PREDICATE(logical_or);
    RADIX_PREDICATE(logical_xor);
    RADIX_PREDICATE(logical_not);
#undef RADIX_PREDICATE
    fastcall<3>(m, "where", "condition, x, y, *, out=None, device=None",
                [](PyObject* const* args, PyObject* out) -> py::object {
                    if (!out && PyBool_Check(args[0])) {
                        const bool choose_x = args[0] == Py_True;
                        if (PyBool_Check(args[1]) && PyBool_Check(args[2]))
                            return py::reinterpret_borrow<py::object>(args[choose_x ? 1 : 2]);
                        double x, y;
                        if (real_value(args[1], x) && real_value(args[2], y))
                            return py::float_(arithmetic::where(choose_x, x, y));
                    }
                    if (auto v = where<double>(args, out)) return v;
                    return where<float>(args, out);
                });
}
