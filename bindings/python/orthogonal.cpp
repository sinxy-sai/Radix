#include "matrices.hpp"
#include <radix/linalg/orthogonal.hpp>
#include <pybind11/stl.h>

namespace {
using namespace radix;
using binding::matrices::matrix;
using binding::matrices::result;
using Cutoff = std::optional<double>;

template <class Solution> py::tuple pack(Solution v) {
    return py::make_tuple(result(std::move(v.x)), result(std::move(v.residuals)), v.rank,
                          result(std::move(v.singular_values)));
}

template <Real T> void precision(py::module_ m) {
    using ArrayType = binding::Array<T>;
    m.def(
        "qr",
        [](const ArrayType& x) {
            const auto a = matrix(x);
            auto value = binding::compute([&] { return linalg::qr(a); });
            return py::make_tuple(result(std::move(value.q)), result(std::move(value.r)));
        },
        py::arg("a").noconvert());
    m.def(
        "eigh",
        [](const ArrayType& x) {
            const auto a = matrix(x);
            auto value = binding::compute([&] { return linalg::eigh(a); });
            return py::make_tuple(result(std::move(value.values)), result(std::move(value.vectors)));
        },
        py::arg("a").noconvert());
    m.def(
        "eigvalsh",
        [](const ArrayType& x) {
            const auto a = matrix(x);
            return result(binding::compute([&] { return linalg::eigvalsh(a); }));
        },
        py::arg("a").noconvert());
    m.def(
        "svd",
        [](const ArrayType& x) {
            const auto a = matrix(x);
            auto value = binding::compute([&] { return linalg::svd(a); });
            return py::make_tuple(result(std::move(value.u)), result(std::move(value.s)),
                                  result(std::move(value.vt)));
        },
        py::arg("a").noconvert());
    m.def(
        "svdvals",
        [](const ArrayType& x) {
            const auto a = matrix(x);
            return result(binding::compute([&] { return linalg::svdvals(a); }));
        },
        py::arg("a").noconvert());
    m.def(
        "matrix_rank",
        [](const ArrayType& x, Cutoff cutoff) {
            const auto a = matrix(x);
            return binding::compute([&] { return linalg::matrix_rank(a, cutoff); });
        },
        py::arg("a").noconvert(), py::arg("rcond"));
    m.def(
        "pinv",
        [](const ArrayType& x, Cutoff cutoff) {
            const auto a = matrix(x);
            return result(binding::compute([&] { return linalg::pinv(a, cutoff); }));
        },
        py::arg("a").noconvert(), py::arg("rcond"));
    m.def(
        "lstsq",
        [](const ArrayType& x, const ArrayType& b, Cutoff cutoff) {
            const auto a = matrix(x);
            if (b.ndim() == 1) {
                const auto rhs = binding::values(b);
                return pack(binding::compute([&] { return linalg::lstsq(a, rhs, cutoff); }));
            }
            if (b.ndim() != 2) throw ShapeError("expected a vector or matrix right-hand side");
            const auto rhs = matrix(b);
            return pack(binding::compute([&] { return linalg::lstsq(a, rhs, cutoff); }));
        },
        py::arg("a").noconvert(), py::arg("b").noconvert(), py::arg("rcond"));
}

} // namespace

void bind_orthogonal(py::module_ m) {
    precision<double>(m);
    precision<float>(m);
}
