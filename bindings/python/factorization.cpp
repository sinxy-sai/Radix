#include "fastcall.hpp"
#include "matrices.hpp"
#include <radix/linalg/factorization.hpp>

namespace {
using namespace radix;
using linalg::LUFactor;

using binding::matrices::matrix;
using binding::matrices::result;

enum class System { solve, inv, det, slogdet, cholesky };

template <System Op, Real T> py::object direct(PyObject* const* args) {
    if (!binding::dense<T>(args[0])) return {};
    const auto a = py::reinterpret_borrow<binding::Array<T>>(args[0]);
    const auto left = matrix(a);
    if constexpr (Op == System::solve) {
        if (!binding::dense<T>(args[1])) return {};
        const auto b = py::reinterpret_borrow<binding::Array<T>>(args[1]);
        if (b.ndim() == 1) {
            const auto rhs = binding::values(b);
            auto x = binding::compute([&] { return linalg::solve(left, rhs); });
            return binding::array_result(std::move(x), 1, b.shape());
        }
        const auto rhs = matrix(b);
        return result(binding::compute([&] { return linalg::solve(left, rhs); }));
    } else if constexpr (Op == System::inv) {
        return result(binding::compute([&] { return linalg::inv(left); }));
    } else if constexpr (Op == System::det) {
        return py::float_(binding::compute([&] { return linalg::det(left); }));
    } else if constexpr (Op == System::slogdet) {
        const auto [sign, log] = binding::compute([&] { return linalg::slogdet(left); });
        return py::make_tuple(sign, log);
    } else {
        return result(binding::compute([&] { return linalg::cholesky(left); }));
    }
}

template <System Op> void bind_direct(py::module_ m, const char* name) {
    constexpr bool solve = Op == System::solve;
    binding::fastcall<solve ? 2 : 1, binding::CallForm::positional>(m, name, solve ? "a, b" : "a",
                                                                    [](PyObject* const* args, PyObject*) {
                                                                        if (auto v = direct<Op, double>(args))
                                                                            return v;
                                                                        return direct<Op, float>(args);
                                                                    });
}

template <Real T> void bind_precision(py::module_ m, py::class_<LUFactor>& cls) {
    m.def(
        "lu_factor",
        [](const binding::Array<T>& a) {
            const auto view = matrix(a);
            return binding::compute([&] { return LUFactor(view); });
        },
        py::arg("a").noconvert());
    m.def(
        "cholesky",
        [](const binding::Array<T>& a) {
            const auto view = matrix(a);
            return result(binding::compute([&] { return linalg::cholesky(view); }));
        },
        py::arg("a").noconvert());
    cls.def(
        "solve",
        [](const LUFactor& factor, const binding::Array<T>& b) {
            if (b.ndim() == 1) {
                const auto rhs = binding::values(b);
                auto x = binding::compute([&] { return factor.solve(rhs); });
                return binding::array_result(std::move(x), 1, b.shape());
            }
            if (b.ndim() != 2) throw ShapeError("expected a vector or matrix right-hand side");
            const auto rhs = matrix(b);
            return result(binding::compute([&] { return factor.solve(rhs); }));
        },
        py::arg("b").noconvert());
}

} // namespace

void bind_factorization(py::module_ m) {
    py::register_exception<linalg::LinAlgError>(m, "LinAlgError", PyExc_ArithmeticError);
    py::class_<LUFactor> cls(m, "LUFactor");
    cls.def_property_readonly("size", &LUFactor::size)
        .def_property_readonly("singular", &LUFactor::singular)
        .def_property_readonly("permutation",
                               [](const LUFactor& f) {
                                   py::array_t<py::ssize_t> p(f.size());
                                   std::copy(f.permutation().begin(), f.permutation().end(),
                                             p.mutable_data());
                                   return p;
                               })
        .def_property_readonly(
            "lower", [](const LUFactor& f) { return result(binding::compute([&] { return f.lower(); })); })
        .def_property_readonly(
            "upper", [](const LUFactor& f) { return result(binding::compute([&] { return f.upper(); })); })
        .def("det", &LUFactor::det)
        .def("slogdet",
             [](const LUFactor& f) {
                 const auto [sign, value] = f.slogdet();
                 return py::make_tuple(sign, value);
             })
        .def("inv", [](const LUFactor& f, bool single) {
            if (single) return result(binding::compute([&] { return f.inverse<float>(); }));
            return result(binding::compute([&] { return f.inverse<double>(); }));
        });
    bind_precision<double>(m, cls);
    bind_precision<float>(m, cls);
    bind_direct<System::solve>(m, "solve");
    bind_direct<System::inv>(m, "inv");
    bind_direct<System::det>(m, "det");
    bind_direct<System::slogdet>(m, "slogdet");
    bind_direct<System::cholesky>(m, "cholesky");
}
