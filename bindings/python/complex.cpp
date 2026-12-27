#include "paired.hpp"
#include "tensor/host/complex_steps.hpp"

namespace {
using namespace radix;
using namespace binding;
using Op = tensor::Operation;

template <ComplexScalar T, Scalar U, std::size_t N>
py::object direct(Op op, PyObject* const* args, PyObject* out) {
    DenseArguments<T, N> input;
    if (!input.read(args)) return {};
    const auto write = [&](std::span<U> dst) {
        if constexpr (std::same_as<T, U>) {
            tensor::detail::complex_step(op, input.inputs[0], input.inputs[N - 1], dst);
        } else {
            tensor::detail::complex_component(op, input.inputs[0], dst);
        }
    };
    if (!input.owner) {
        if (out) return {};
        U result;
        write({&result, 1});
        return py::cast(result);
    }
    const auto shape = input.shape();
    const auto n = static_cast<std::size_t>(shape.size());
    Buffer<U> storage;
    std::span<U> dst;
    if (out) {
        if (!dense<U>(out)) return {};
        auto target = py::reinterpret_borrow<binding::Array<U>>(out);
        if (!target.writeable() || !equal_shape(target, shape)) return {};
        dst = {target.mutable_data(), n};
        for (const auto src : input.inputs) {
            if constexpr (std::same_as<T, U>)
                if (src.data() == dst.data() && src.size() == n) continue;
            if (memory::overlaps(src, dst)) return {};
        }
    } else {
        storage = memory::detail::BufferAccess::output<U>(n);
        dst = storage.span();
    }
    if (n <= 64)
        write(dst);
    else
        compute(write, dst);
    if (out) return py::reinterpret_borrow<py::object>(out);
    if (shape.ndim() == 0) return py::cast(storage[0]);
    return array_result(std::move(storage), static_cast<int>(shape.ndim()), shape.shape());
}

template <Op op> void bind(py::module_ m, const char* name) {
    constexpr auto n = tensor::arity(op);
    fastcall<n>(m, name, n == 1 ? "x, *, out=None, device=None" : "x, y, *, out=None, device=None",
                [](PyObject* const* args, PyObject* out) {
                    constexpr bool component =
                        op == Op::magnitude || op == Op::angle || op == Op::real || op == Op::imag;
                    using D = std::conditional_t<component, double, Complex<double>>;
                    using F = std::conditional_t<component, float, Complex<float>>;
                    if (auto v = direct<Complex<double>, D, n>(op, args, out)) return v;
                    return direct<Complex<float>, F, n>(op, args, out);
                });
}

template <ComplexScalar T> py::object sincos_pair(PyObject* const* args, PyObject* out) {
    return paired<T, T>(
        args, out, [](auto x) { return elementary::sincos<T>(x); }, elementary::sincos_into<T>,
        std::index_sequence<0>{});
}
} // namespace

void bind_complex(py::module_ m) {
    bind<Op::negate>(m, "negate");
    bind<Op::conj>(m, "conj");
    bind<Op::add>(m, "add");
    bind<Op::subtract>(m, "subtract");
    bind<Op::multiply>(m, "multiply");
    bind<Op::divide>(m, "divide");
    bind<Op::real>(m, "real");
    bind<Op::imag>(m, "imag");
    bind<Op::sqrt>(m, "sqrt");
    bind<Op::exp>(m, "exp");
    bind<Op::exp2>(m, "exp2");
    bind<Op::expm1>(m, "expm1");
    bind<Op::log>(m, "log");
    bind<Op::log2>(m, "log2");
    bind<Op::log10>(m, "log10");
    bind<Op::log1p>(m, "log1p");
    bind<Op::sin>(m, "sin");
    bind<Op::cos>(m, "cos");
    bind<Op::tan>(m, "tan");
    bind<Op::asin>(m, "asin");
    bind<Op::acos>(m, "acos");
    bind<Op::atan>(m, "atan");
    bind<Op::sinh>(m, "sinh");
    bind<Op::cosh>(m, "cosh");
    bind<Op::tanh>(m, "tanh");
    bind<Op::asinh>(m, "asinh");
    bind<Op::acosh>(m, "acosh");
    bind<Op::atanh>(m, "atanh");
    bind<Op::pow>(m, "pow");
    bind<Op::magnitude>(m, "abs");
    bind<Op::angle>(m, "angle");
    fastcall<1>(m, "sincos", "x, *, out=None, device=None", [](PyObject* const* args, PyObject* out) {
        if (auto v = sincos_pair<Complex<double>>(args, out)) return v;
        return sincos_pair<Complex<float>>(args, out);
    });
}
