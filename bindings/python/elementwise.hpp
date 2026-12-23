#pragma once

#include "arrays.hpp"

namespace binding {

template<class T>
using Unary = radix::Buffer<T> (*)(radix::VectorView<T>);
template<class T>
using Binary = radix::Buffer<T> (*)(radix::VectorView<T>, radix::VectorView<T>);

// Register exact array overloads first. Python restores the broadcast shape.
template<class T>
void unary_array(py::module_ m, const char* name, Unary<T> fn) {
    m.def(name, [fn](const Array<T>& x) {
        return output<T>(compute(fn, values(x)), {x.size()});
    }, py::arg("x").noconvert());
}

template<class T>
void binary_array(py::module_ m, const char* name, Binary<T> fn) {
    m.def(name, [fn](const Array<T>& x, const Array<T>& y) {
        auto out = compute(fn, values(x), values(y));
        const auto count = static_cast<py::ssize_t>(out.size());
        return output<T>(std::move(out), {count});
    }, py::arg("x").noconvert(), py::arg("y").noconvert());
}

inline void unary(py::module_ m, const char* name, double (*scalar)(double),
                  Unary<float> f32, Unary<double> f64) {
    unary_array(m, name, f32);
    unary_array(m, name, f64);
    m.def(name, scalar);
}

inline void binary(py::module_ m, const char* name, double (*scalar)(double, double),
                   Binary<float> f32, Binary<double> f64) {
    binary_array(m, name, f32);
    binary_array(m, name, f64);
    m.def(name, scalar);
}

}  // namespace binding
