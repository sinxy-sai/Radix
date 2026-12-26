#pragma once

#include <radix/core/precision.hpp>
#include <pybind11/numpy.h>

namespace binding {
namespace py = pybind11;
using radix::DType;

inline DType code(const py::dtype& t) {
    switch (t.kind()) {
        case 'b': return DType::boolean;
        case 'i': case 'u': {
            const bool sign = t.kind() == 'i';
            switch (t.itemsize()) {
                case 1: return sign ? DType::int8 : DType::uint8;
                case 2: return sign ? DType::int16 : DType::uint16;
                case 4: return sign ? DType::int32 : DType::uint32;
                case 8: return sign ? DType::int64 : DType::uint64;
            }
            break;
        }
        case 'f':
            if (t.itemsize() == 2) return DType::float16;
            return t.itemsize() == 4 ? DType::float32 : DType::float64;
        case 'c': return t.itemsize() == 8 ? DType::complex64 : DType::complex128;
    }
    throw py::type_error("unsupported numeric dtype");
}

inline py::dtype dtype(DType type) {
    switch (type) {
        case DType::boolean: return py::dtype::of<bool>();
        case DType::int32: return py::dtype::of<std::int32_t>();
        case DType::float32: return py::dtype::of<float>();
        case DType::float64: return py::dtype::of<double>();
        case DType::complex64: return py::dtype::of<radix::Complex<float>>();
        case DType::complex128: return py::dtype::of<radix::Complex<double>>();
        default: throw py::type_error("invalid computation dtype");
    }
}

template<class Fn>
auto visit_type(py::handle input, const Fn& fn) {
    if (py::array_t<float,0>::check_(input)) return fn.template operator()<float>();
    if (py::array_t<double,0>::check_(input)) return fn.template operator()<double>();
    if (py::array_t<radix::Complex<float>,0>::check_(input)) return fn.template operator()<radix::Complex<float>>();
    if (py::array_t<radix::Complex<double>,0>::check_(input)) return fn.template operator()<radix::Complex<double>>();
    throw py::type_error("expected a native floating or complex array");
}

}  // namespace binding
