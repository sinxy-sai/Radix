#include "fastcall.hpp"
#include "strided.hpp"

#include <radix/linalg/products.hpp>
#include <radix/tensor.hpp>

namespace {
using namespace binding;
using namespace radix;

bool parse_axes(PyObject* value, std::optional<Axes>& axes) {
    if (!value || value == Py_None) return true;
    auto& result = axes.emplace();
    const auto append = [&](PyObject* item) {
        if (!PyLong_CheckExact(item)) return false;
        const auto index = PyLong_AsSsize_t(item);
        if (index == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        result.push_back(index);
        return true;
    };
    if (!PyTuple_CheckExact(value)) return append(value);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i)
        if (!append(PyTuple_GET_ITEM(value, i))) return false;
    return true;
}

template <Scalar T>
py::object reduce_array(PyObject* arg, const CallOptions& options, Reduction op,
                        const std::optional<Axes>& axes) {
    if (!native_view<T>(arg)) return {};
    const auto a = py::reinterpret_borrow<py::array>(arg);
    if constexpr (ComplexScalar<T>)
        if (op != Reduction::sum && op != Reduction::mean && op != Reduction::product) return {};
    if (options.out && !dense<T>(options.out)) return {};
    if constexpr (Real<T>) {
        if (!axes && !options.keep && !options.out && (a.flags() & py::array::c_style) &&
            (op == Reduction::sum || op == Reduction::mean || op == Reduction::norm)) {
            const VectorView<T> src{static_cast<const T*>(a.data()), static_cast<std::size_t>(a.size())};
            const auto run = [&] {
                if (op == Reduction::sum) return linalg::sum(src);
                if (op == Reduction::mean) return linalg::mean(src);
                return linalg::norm(src);
            };
            return typed_scalar_result(src.size() <= 512 ? run() : compute(run));
        }
    }
    const auto src = borrow<const T>(arg);
    const ReductionPlan plan(src.layout(), axes, options.keep);
    const auto& shape = plan.shape();
    const auto rank = static_cast<py::ssize_t>(shape.size());
    Buffer<T> storage;
    std::span<T> dst;
    if (options.out) {
        auto out = py::reinterpret_borrow<binding::Array<T>>(options.out);
        if (!out.writeable() || out.ndim() != rank ||
            !std::equal(shape.begin(), shape.end(), out.shape(),
                        [](auto n, auto d) { return n == std::size_t(d); }))
            return {};
        dst = {out.mutable_data(), plan.rows()};
        if (memory::overlaps(src.storage(), dst)) return {};
    } else {
        storage = memory::detail::BufferAccess::output<T>(plan.rows());
        dst = storage.span();
    }
    const auto run = [&] { reduce_into<T>({dst, shape}, src, op, plan); };
    if (std::max(src.size(), plan.rows()) <= 512)
        run();
    else
        compute(run);
    if (options.out) return py::reinterpret_borrow<py::object>(options.out);
    if (!rank) return typed_scalar_result(storage[0]);
    std::vector<py::ssize_t> dims(shape.begin(), shape.end());
    return array_result(std::move(storage), static_cast<int>(rank), dims.data());
}

template <Reduction Op> void bind(py::module_ m, const char* name) {
    fastcall<1, CallForm::reduction>(m, name, "x, axis=None, *, keepdims=False, out=None, device=None",
                                     [](PyObject* x, const CallOptions& options) -> py::object {
                                         std::optional<Axes> axes;
                                         if (!parse_axes(options.axis, axes)) return {};
                                         if (auto v = reduce_array<double>(x, options, Op, axes)) return v;
                                         if (auto v = reduce_array<float>(x, options, Op, axes)) return v;
                                         if constexpr (Op == Reduction::sum || Op == Reduction::mean ||
                                                       Op == Reduction::product) {
                                             if (auto v = reduce_array<Complex<double>>(x, options, Op, axes))
                                                 return v;
                                             return reduce_array<Complex<float>>(x, options, Op, axes);
                                         }
                                         return {};
                                     });
}

} // namespace

void bind_reductions(py::module_ m) {
    bind<Reduction::sum>(m, "sum");
    bind<Reduction::mean>(m, "mean");
    bind<Reduction::product>(m, "prod");
    bind<Reduction::minimum>(m, "min");
    bind<Reduction::maximum>(m, "max");
    bind<Reduction::norm>(m, "norm");
}
