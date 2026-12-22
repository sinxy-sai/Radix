#include <radix/math.hpp>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace py = pybind11;

namespace {

template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

// Keep the array handle alive across the native call. An ndarray may be
// contiguous yet unaligned, e.g. when constructed over a byte buffer.
template <class T>
Array<T> input(py::handle obj, int rank, const std::string& name) {
    auto a = py::array::ensure(obj);
    if (!a) throw py::type_error(name + " must be a rectangular numeric array");
    if (a.ndim() != rank)
        throw py::value_error(name + " must be " + std::to_string(rank) + "-dimensional");
    const char kind = a.dtype().kind();
    const bool real = kind == 'b' || kind == 'i' || kind == 'u' || kind == 'f';
    if (!real && !(std::is_same_v<T, radix::Complex> && kind == 'c'))
        throw py::type_error(name + " has an unsupported numeric type");
    auto converted = Array<T>::ensure(a);
    if (!converted) throw py::type_error("cannot convert " + name);
    if (reinterpret_cast<std::uintptr_t>(converted.data()) % alignof(T) != 0)
        converted = converted.attr("copy")().template cast<Array<T>>();
    return converted;
}

template <class T>
std::span<const T> flat(const Array<T>& a) {
    return {a.data(), static_cast<std::size_t>(a.size())};
}

radix::MatrixView matrix(const Array<double>& a) {
    return {flat(a), static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

// All arguments are native values or non-owning views by this point.
template <class Function, class... Args>
auto compute(Function fn, Args... args) {
    py::gil_scoped_release unlock;
    return fn(args...);
}

// The ndarray keeps the native allocation alive without copying the result.
template <class T, class Owner>
py::array_t<T> output(Owner value, py::array::ShapeContainer shape) {
    auto owner = std::make_unique<Owner>(std::move(value));
    py::capsule lifetime(owner.get(), [](void* p) { delete static_cast<Owner*>(p); });
    const auto data = owner.release()->data();
    return py::array_t<T>(shape, data, lifetime);
}

template <class Function>
auto matrices(Function fn, py::handle left, py::handle right,
              const char* left_name, const char* right_name) {
    const auto a = input<double>(left, 2, left_name);
    const auto b = input<double>(right, 2, right_name);
    auto result = compute(fn, matrix(a), matrix(b));
    const auto rows = static_cast<py::ssize_t>(result.rows());
    const auto cols = static_cast<py::ssize_t>(result.cols());
    return output<double>(std::move(result), {rows, cols});
}

template <class Function>
auto transform(Function fn, py::handle obj) {
    const auto x = input<radix::Complex>(obj, 1, "x");
    auto result = compute(fn, flat(x));
    return output<radix::Complex>(std::move(result), {x.size()});
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    using py::arg;
    m.doc() = "Radix C++ numerical kernels";
    m.attr("__version__") = RADIX_VERSION;
    m.def("sqrt", &radix::sqrt, arg("x"), "Binary64 square root. Negative inputs return NaN.");
    m.def("sum", [](py::handle x) {
        const auto a = input<double>(x, 1, "x");
        return compute(radix::sum, flat(a));
    }, arg("x"), "Compensated sum of a real vector.");
    m.def("dot", [](py::handle a, py::handle b) {
        const auto x = input<double>(a, 1, "a");
        const auto y = input<double>(b, 1, "b");
        return compute(radix::dot, flat(x), flat(y));
    }, arg("a"), arg("b"), "Dot product of two real vectors of equal length.");
    m.def("norm", [](py::handle x) {
        const auto a = input<double>(x, 1, "x");
        return compute(radix::norm, flat(a));
    }, arg("x"), "Euclidean length of a real vector, with scaling before squaring.");
    m.def("matmul", [](py::handle a, py::handle b) {
        return matrices(radix::matmul, a, b, "a", "b");
    }, arg("a"), arg("b"), "Multiply real matrices with shapes (m, k) and (k, n).");
    m.def("correlate2d", [](py::handle image, py::handle kernel) {
        return matrices(radix::correlate2d, image, kernel, "image", "kernel");
    }, arg("image"), arg("kernel"), "2D correlation with an odd kernel and replicated edges.");
    m.def("fft", [](py::handle x) { return transform(radix::fft, x); },
          arg("x"), "Unnormalized forward FFT. Length must be a positive power of two.");
    m.def("ifft", [](py::handle x) { return transform(radix::ifft, x); },
          arg("x"), "Inverse FFT scaled by 1/N. Length must be a positive power of two.");
}
