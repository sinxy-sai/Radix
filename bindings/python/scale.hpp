#pragma once

#include "elementwise.hpp"
#include <radix/elementary/decompose.hpp>
#include <radix/elementary/vector.hpp>

namespace binding {

inline std::int32_t narrow_exponent(std::int64_t e) noexcept {
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(e, -4096, 4096));
}

inline bool scalar_exponent(PyObject* x, std::int32_t& result) {
    if (!PyLong_CheckExact(x) && !numpy_scalar<std::int32_t>(x) && !numpy_scalar<std::int64_t>(x))
        return false;
    int overflow{};
    const auto e = PyLong_AsLongLongAndOverflow(x, &overflow);
    if (PyErr_Occurred()) throw py::error_already_set();
    if (overflow) return false;
    result = narrow_exponent(e);
    return true;
}

// Accept the int32 exponent produced by frexp directly. A Python integer
// and NumPy's default int64 are saturated before narrowing.
template <radix::Real T> py::object scale(PyObject* const* args, PyObject* out) {
    if (!dense<T>(args[0])) return {};
    const auto a = py::reinterpret_borrow<Array<T>>(args[0]);
    const auto x = values(a);
    std::int32_t scalar{};
    radix::VectorView<std::int32_t> exponent;
    radix::VectorView<std::int64_t> wide;
    if (dense<std::int32_t>(args[1])) {
        const auto k = py::reinterpret_borrow<Array<std::int32_t>>(args[1]);
        if (!equal_shape(a, k) && k.ndim() != 0) return {};
        exponent = values(k);
    } else if (dense<std::int64_t>(args[1])) {
        const auto k = py::reinterpret_borrow<Array<std::int64_t>>(args[1]);
        if (!equal_shape(a, k) && k.ndim() != 0) return {};
        wide = values(k);
    } else if (scalar_exponent(args[1], scalar)) {
        exponent = {&scalar, 1};
    } else
        return {};

    radix::Buffer<T> storage;
    std::span<T> dst;
    if (out) {
        if (!dense<T>(out)) return {};
        auto target = py::reinterpret_borrow<Array<T>>(out);
        if (!target.writeable() || !equal_shape(a, target)) return {};
        dst = {target.mutable_data(), x.size()};
        if ((x.data() != dst.data() && radix::memory::overlaps(x, dst)) ||
            radix::memory::overlaps(exponent, dst) || radix::memory::overlaps(wide, dst))
            return {};
    } else {
        storage = radix::memory::detail::BufferAccess::output<T>(x.size());
        dst = storage.span();
    }
    auto run = [&] {
        radix::Buffer<std::int32_t> converted;
        if (!wide.empty()) {
            converted = radix::memory::detail::BufferAccess::output<std::int32_t>(wide.size());
            std::transform(wide.begin(), wide.end(), converted.data(), narrow_exponent);
            exponent = converted.span();
        }
        radix::elementary::ldexp_into(x, exponent, dst);
    };
    if (x.size() <= 4096)
        run();
    else
        compute(run);
    if (out) return py::reinterpret_borrow<py::object>(out);
    return restore(std::move(storage), a);
}

template <bool BaseTwo> void bind_scale(py::module_ m) {
    fastcall<2>(m, BaseTwo ? "scalbn" : "ldexp", "x, exponent, *, out=None, device=None",
                [](PyObject* const* args, PyObject* out) -> py::object {
                    double x;
                    std::int32_t e;
                    if (!out && real_value(args[0], x) && scalar_exponent(args[1], e)) {
                        if (numpy_scalar<float>(args[0]))
                            return py::float_(radix::elementary::ldexp(static_cast<float>(x), e));
                        return py::float_(radix::elementary::ldexp(x, e));
                    }
                    if (auto v = scale<double>(args, out)) return v;
                    return scale<float>(args, out);
                });
}

} // namespace binding
