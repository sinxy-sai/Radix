#pragma once

#include "strided.hpp"
#include "fastcall.hpp"
#include "core/backend/strided.hpp"
#include <algorithm>
#include <array>
#include <tuple>
#include <string>

namespace binding {

template <class T> using Unary = radix::Buffer<T> (*)(radix::VectorView<T>);
template <class T> using Binary = radix::Buffer<T> (*)(radix::VectorView<T>, radix::VectorView<T>);

inline bool scalar_input(py::handle x) noexcept {
    return PyFloat_CheckExact(x.ptr()) || PyLong_CheckExact(x.ptr()) || PyBool_Check(x.ptr());
}

inline double as_double(py::handle x) {
    const double v = PyFloat_AsDouble(x.ptr());
    if (v == -1. && PyErr_Occurred()) throw py::error_already_set();
    return v;
}

template <radix::Real T> py::object restore(radix::Buffer<T> out, const Array<T>& shape) {
    if (shape.size() != static_cast<py::ssize_t>(out.size()))
        throw radix::ShapeError("unexpected elementwise result length");
    if (shape.ndim() == 0) return py::float_(static_cast<double>(out[0]));
    return array_result(std::move(out), static_cast<int>(shape.ndim()), shape.shape());
}

template <radix::Real T> py::object run(Unary<T> fn, py::handle input) {
    const auto x = py::reinterpret_borrow<Array<T>>(input);
    return restore(compute(fn, values(x)), x);
}

template <radix::Real T, class Into>
py::object run(Binary<T> fn, Into write, py::handle left, py::handle right) {
    const auto x = py::reinterpret_borrow<Array<T>>(left);
    const auto y = py::reinterpret_borrow<Array<T>>(right);
    if (equal_shape(x, y) || (x.size() == 1 && x.ndim() <= y.ndim()))
        return restore(compute(fn, values(x), values(y)), y);
    if (y.size() == 1 && y.ndim() <= x.ndim()) return restore(compute(fn, values(x), values(y)), x);
    return strided<T>(write, py::none(), left, right);
}

// The public function is the fallback. Common positional calls need neither
// a Python frame nor a separate device query through pybind11. Only accept
// exact built-in types here so expression objects always reach Python.
template <class T> bool numpy_scalar(PyObject* obj) {
    static auto* type = py::dtype::of<T>().attr("type").ptr();
    return reinterpret_cast<PyObject*>(Py_TYPE(obj)) == type;
}

// Selection and scaling normally infer storage from np.asarray. Integers
// outside int64 can require a uint64 or object dtype. Leave that distinction
// and any resulting diagnostics to the regular input policy.
inline bool real_value(PyObject* arg, double& value) {
    if (PyFloat_CheckExact(arg)) {
        value = PyFloat_AS_DOUBLE(arg);
    } else if (PyLong_CheckExact(arg) || PyBool_Check(arg)) {
        int overflow{};
        const auto v = PyLong_AsLongLongAndOverflow(arg, &overflow);
        if (overflow) return false;
        if (v == -1 && PyErr_Occurred()) throw py::error_already_set();
        value = static_cast<double>(v);
    } else if (numpy_scalar<double>(arg) || numpy_scalar<float>(arg)) {
        value = as_double(arg);
    } else {
        return false;
    }
    return true;
}

// Array and scalar arguments share the vector kernels. Built-in numbers
// promote to binary64. A binary32 array with a Python scalar must therefore
// go through normal promotion, while np.float32 is safe to borrow here.
template <radix::Scalar T, std::size_t N> struct DenseArguments {
    std::array<T, N> scalars{};
    std::array<radix::VectorView<T>, N> inputs;
    PyObject* owner{};

    bool read(PyObject* const* args) {
        for (std::size_t i = 0; i < N; ++i) {
            if (dense<T>(args[i])) {
                const auto a = py::reinterpret_borrow<Array<T>>(args[i]);
                if (owner && !equal_shape(a, shape())) return false;
                owner = args[i];
                inputs[i] = values(a);
            } else if constexpr (radix::ComplexScalar<T>) {
                if (!numpy_scalar<T>(args[i]) &&
                    !(std::same_as<T, radix::Complex<double>> && PyComplex_CheckExact(args[i])))
                    return false;
                const auto z = PyComplex_AsCComplex(args[i]);
                if (z.real == -1. && PyErr_Occurred()) throw py::error_already_set();
                using R = typename T::value_type;
                scalars[i] = T(static_cast<R>(z.real), static_cast<R>(z.imag));
                inputs[i] = {&scalars[i], 1};
            } else if (numpy_scalar<T>(args[i]) || (std::same_as<T, double> && scalar_input(args[i]))) {
                scalars[i] = static_cast<T>(as_double(args[i]));
                inputs[i] = {&scalars[i], 1};
            } else
                return false;
        }
        return true;
    }

    Array<T> shape() const { return py::reinterpret_borrow<Array<T>>(owner); }
};

template <class T, auto Kernel, auto Write, bool Short, std::size_t... I>
py::object broadcast(PyObject* const* args, PyObject* out, std::index_sequence<I...>) {
    DenseArguments<T, sizeof...(I)> args_view;
    if (!args_view.read(args) || !args_view.owner) return {};
    const auto& inputs = args_view.inputs;
    const auto shape = args_view.shape();
    const bool small = shape.nbytes() <= (Short ? 65536 : 256);
    if (out) {
        if (!dense<T>(out)) return {};
        auto dst = py::reinterpret_borrow<Array<T>>(out);
        if (!dst.writeable() || !equal_shape(dst, shape)) return {};
        std::span<T> data(dst.mutable_data(), static_cast<std::size_t>(dst.size()));
        for (auto src : inputs)
            if (src.data() != data.data() && radix::memory::overlaps(src, data)) return {};
        if (small)
            Write(inputs[I]..., data);
        else
            compute(Write, inputs[I]..., data);
        return dst;
    }
    if (small) return restore(Kernel(inputs[I]...), shape);
    return restore(compute(Kernel, inputs[I]...), shape);
}

template <class T, auto Kernel, auto Write, auto Scalar, radix::backend::Op Op, bool Short, std::size_t... I>
py::object direct(PyObject* const* args, PyObject* out, std::index_sequence<I...>) {
    if (!out && (numpy_scalar<T>(args[I]) && ...))
        return py::float_(static_cast<double>(Scalar(static_cast<T>(as_double(args[I]))...)));
    const auto views = [&] {
        using Index = std::index_sequence<I...>;
        return view_entry<T>(args, out, Write, Short, Index{},
                             radix::backend::direct_line<Op, Scalar, T>(Index{}));
    };
    const auto* type = py::detail::npy_api::get().PyArray_Type_;
    if (!(dense<T>(args[I]) && ...)) {
        if constexpr (sizeof...(I) > 1) {
            if (((Py_TYPE(args[I]) != type) || ...))
                return broadcast<T, Kernel, Write, Short>(args, out, std::index_sequence<I...>{});
        }
        return views();
    }
    auto run = [&](const Array<T>& x, const auto&... rest) -> py::object {
        if (!(equal_shape(x, rest) && ...)) return views();
        // Limit GIL retention for operations with expensive rounding repairs.
        const bool small = x.nbytes() <= (Short ? 65536 : 256);
        if (out) {
            if (Py_TYPE(out) != type || !ready<T>(out)) return views();
            auto dst = py::reinterpret_borrow<Array<T>>(out);
            if (!dst.writeable() || !equal_shape(x, dst)) return {};
            // Leave partial overlap and its exception translation to pybind11.
            std::span<T> data(dst.mutable_data(), static_cast<std::size_t>(dst.size()));
            auto safe = [&](const Array<T>& src) {
                return src.data() == data.data() || !radix::memory::overlaps(values(src), data);
            };
            if (!safe(x) || !(safe(rest) && ...)) return {};
            if (small)
                Write(values(x), values(rest)..., data);
            else
                compute(Write, values(x), values(rest)..., data);
            return dst;
        }
        if (small) return restore(Kernel(values(x), values(rest)...), x);
        return restore(compute(Kernel, values(x), values(rest)...), x);
    };
    return run(py::reinterpret_borrow<Array<T>>(args[I])...);
}

template <auto F32, auto F64, auto I32, auto I64, auto S32, auto S64, radix::backend::Op Op, bool Short,
          std::size_t... I>
void fast_entry(py::module_ m, const char* name, std::index_sequence<I...>) {
    const auto* parameters = sizeof...(I) == 1 ? "x, *, out=None, device=None"
                             : sizeof...(I) == 3
                                 ? (std::string_view(name) == "clip" ? "x, lo, hi, *, out=None, device=None"
                                                                     : "x, y, z, *, out=None, device=None")
                             : std::string_view(name) == "atan2" ? "y, x, *, out=None, device=None"
                                                                 : "x, y, *, out=None, device=None";
    fastcall<sizeof...(I), CallForm::elementwise, S64>(
        m, name, parameters, [](PyObject* const* args, PyObject* out) -> py::object {
            if (!out && (scalar_input(args[I]) && ...)) return py::float_(S64(as_double(args[I])...));
            using Indices = std::index_sequence<I...>;
            if (auto v = direct<double, F64, I64, S64, Op, Short>(args, out, Indices{})) return v;
            return direct<float, F32, I32, S32, Op, Short>(args, out, Indices{});
        });
}

template <Unary<float> f32, Unary<double> f64, auto I32, auto I64, float (*S32)(float),
          double (*S64)(double) noexcept, radix::backend::Op Op, bool Short = false>
void unary(py::module_ m, const char* name) {
    m.def((std::string(name) + "_into").c_str(), [](py::handle x, py::handle out, py::handle normalize) {
        if (ready<double>(x)) return into<double, Short>(I64, out, x);
        if (ready<float>(x)) return into<float, Short>(I32, out, x);
        const auto a = normalize(x);
        return py::array_t<float, 0>::check_(a) ? into<float>(I32, out, a) : into<double>(I64, out, a);
    });
    fast_entry<f32, f64, I32, I64, S32, S64, Op, Short>(m, name, std::make_index_sequence<1>{});
    m.def(
        name,
        [=](py::handle x, py::handle normalize) -> py::object {
            if (scalar_input(x)) return py::float_(S64(as_double(x)));
            const auto a = normalize.is_none() ? py::reinterpret_borrow<py::object>(x) : normalize(x);
            if (ready<double>(a)) return run(f64, a);
            if (ready<float>(a)) return run(f32, a);
            if (py::array_t<float, 0>::check_(a)) return strided<float>(I32, py::none(), a);
            return strided<double>(I64, py::none(), a);
        },
        py::arg("x"), py::arg("normalize") = py::none());
}

template <Binary<float> f32, Binary<double> f64, auto I32, auto I64, float (*S32)(float, float),
          double (*S64)(double, double) noexcept, radix::backend::Op Op, bool Short = false>
void binary(py::module_ m, const char* name) {
    m.def((std::string(name) + "_into").c_str(),
          [](py::handle x, py::handle y, py::handle out, py::handle normalize) {
              if (ready<double>(x) && ready<double>(y)) return into<double, Short>(I64, out, x, y);
              if (ready<float>(x) && ready<float>(y)) return into<float, Short>(I32, out, x, y);
              const auto args = normalize(x, y).cast<py::tuple>();
              if (args.size() != 2) throw py::type_error("invalid normalized inputs");
              return py::array_t<float, 0>::check_(args[0]) ? into<float>(I32, out, args[0], args[1])
                                                            : into<double>(I64, out, args[0], args[1]);
          });
    fast_entry<f32, f64, I32, I64, S32, S64, Op, Short>(m, name, std::make_index_sequence<2>{});
    m.def(
        name,
        [=](py::handle x, py::handle y, py::handle normalize) -> py::object {
            if (scalar_input(x) && scalar_input(y)) return py::float_(S64(as_double(x), as_double(y)));
            const auto args = normalize.is_none() ? py::make_tuple(x, y) : normalize(x, y).cast<py::tuple>();
            if (args.size() != 2) throw py::type_error("invalid normalized inputs");
            if (ready<double>(args[0]) && ready<double>(args[1])) return run(f64, I64, args[0], args[1]);
            if (ready<float>(args[0]) && ready<float>(args[1])) return run(f32, I32, args[0], args[1]);
            if (py::array_t<float, 0>::check_(args[0]))
                return strided<float>(I32, py::none(), args[0], args[1]);
            return strided<double>(I64, py::none(), args[0], args[1]);
        },
        py::arg("x"), py::arg("y"), py::arg("normalize") = py::none());
}

template <class T>
using Ternary = radix::Buffer<T> (*)(radix::VectorView<T>, radix::VectorView<T>, radix::VectorView<T>);

template <Ternary<float> f32, Ternary<double> f64, auto I32, auto I64, float (*S32)(float, float, float),
          double (*S64)(double, double, double) noexcept, radix::backend::Op Op, bool Short>
void ternary(py::module_ m, const char* name) {
    fast_entry<f32, f64, I32, I64, S32, S64, Op, Short>(m, name, std::make_index_sequence<3>{});
    m.def((std::string(name) + "_into").c_str(),
          [](py::handle x, py::handle y, py::handle z, py::handle out, py::handle normalize) {
              const auto args = normalize(x, y, z).cast<py::tuple>();
              if (args.size() != 3) throw py::type_error("invalid normalized inputs");
              if (py::array_t<float, 0>::check_(args[0]))
                  return into<float, Short>(I32, out, args[0], args[1], args[2]);
              return into<double, Short>(I64, out, args[0], args[1], args[2]);
          });
}

// The operation name is shared by the allocating and preallocated APIs.
#define RADIX_BIND_KERNEL(kind, ns, name, small)                                                             \
    binding::kind<ns::name<float>, ns::name<double>, ns::name##_into<float>, ns::name##_into<double>,        \
                  ns::name<float>, ns::name<double>, radix::backend::Op::name, small>(m, #name)

} // namespace binding
