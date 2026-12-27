#include "fastcall.hpp"
#include "strided.hpp"
#include <radix/linalg.hpp>
#include <radix/core/program.hpp>

namespace {
using namespace radix;
using namespace binding;
using Op = tensor::Operation;

template <Op op, Scalar T, class Kernel>
py::object matrix_result(PyObject* out, std::size_t m, std::size_t k, std::size_t n, VectorView<T> a,
                         VectorView<T> b, Kernel run) {
    constexpr int rank = op == Op::matmul ? 2 : 1;
    const py::ssize_t shape[]{static_cast<py::ssize_t>(op == Op::vecmat ? n : m),
                              static_cast<py::ssize_t>(n)};
    const auto count = memory::checked_product(m, n);
    Buffer<T> storage;
    std::span<T> dst;
    if (out) {
        auto result = py::reinterpret_borrow<binding::Array<T>>(out);
        if (!result.writeable() || result.ndim() != rank || !std::equal(shape, shape + rank, result.shape()))
            return {};
        dst = {result.mutable_data(), count};
        // The general plan stages aliased outputs before writing.
        if (memory::overlaps(a, dst) || memory::overlaps(b, dst)) return {};
    } else {
        storage = memory::detail::BufferAccess::output<T>(count);
        dst = storage.span();
    }
    if (count <= 512 / std::max<std::size_t>(k, 1))
        run(dst);
    else
        compute(run, dst);
    if (out) return py::reinterpret_borrow<py::object>(out);
    return array_result(std::move(storage), rank, shape);
}

template <Op op, Scalar T, bool Typed = false> py::object direct(PyObject* const* args, PyObject* out) {
    constexpr bool matrix = tensor::matrix_product(op);
    constexpr bool left_matrix = op == Op::matvec || op == Op::matmul;
    constexpr bool right_matrix = op == Op::vecmat || op == Op::matmul;
    constexpr bool binary = op == Op::dot || op == Op::vdot || matrix;
    const bool packed = dense<T>(args[0]) && (!binary || dense<T>(args[1]));
    if (out && !dense<T>(out)) return {};
    if (!packed && (!native_view<T>(args[0]) || (binary && !native_view<T>(args[1])))) return {};
    const auto a = py::reinterpret_borrow<py::array>(args[0]);
    if (op != Op::vdot && a.ndim() != (left_matrix ? 2 : 1)) return {};
    const auto k = static_cast<std::size_t>(op == Op::vdot ? a.size() : a.shape(left_matrix ? 1 : 0));
    const auto m = left_matrix ? static_cast<std::size_t>(a.shape(0)) : 1;
    std::size_t n = 1;
    VectorView<T> y;
    if constexpr (binary) {
        const auto b = py::reinterpret_borrow<py::array>(args[1]);
        if constexpr (op == Op::vdot) {
            if (b.size() != a.size()) return {};
        } else if (b.ndim() != (right_matrix ? 2 : 1) || static_cast<std::size_t>(b.shape(0)) != k)
            return {};
        if constexpr (right_matrix) n = static_cast<std::size_t>(b.shape(1));
        if (packed) y = {static_cast<const T*>(b.data()), static_cast<std::size_t>(b.size())};
    }
    if constexpr (matrix) {
        if (!packed) {
            const auto left = borrow<const T>(args[0]), right = borrow<const T>(args[1]);
            return matrix_result<op, T>(out, m, k, n, left.storage(), right.storage(), [&](std::span<T> dst) {
                if constexpr (op == Op::matmul)
                    linalg::matmul_into<T>(left, right, dst);
                else if constexpr (op == Op::vecmat)
                    linalg::vecmat_into<T>(left, right, dst);
                else
                    linalg::matvec_into<T>(left, right, dst);
            });
        }
        const VectorView<T> x{static_cast<const T*>(a.data()), static_cast<std::size_t>(a.size())};
        return matrix_result<op, T>(out, m, k, n, x, y, [&](std::span<T> dst) {
            if constexpr (op == Op::matmul)
                linalg::matmul_into<T>(MatrixView<T>(x, m, k), MatrixView<T>(y, k, n), dst);
            else if constexpr (op == Op::vecmat)
                linalg::vecmat_into<T>(x, MatrixView<T>(y, k, n), dst);
            else
                linalg::matvec_into<T>(MatrixView<T>(x, m, k), y, dst);
        });
    } else {
        std::span<T> dst;
        if (out) {
            auto result = py::reinterpret_borrow<binding::Array<T>>(out);
            if (!result.writeable() || result.ndim()) return {};
            dst = {result.mutable_data(), 1};
        }
        T value;
        const auto evaluate = [&](const auto& x, const auto& other) {
            const auto run = [&] {
                if constexpr (op == Op::dot || (op == Op::vdot && Real<T>))
                    return linalg::dot<T>(x, other);
                else if constexpr (op == Op::vdot)
                    return linalg::vdot<T>(x, other);
                else if constexpr (op == Op::norm)
                    return linalg::norm<T>(x);
                else if constexpr (op == Op::mean)
                    return linalg::mean<T>(x);
                else {
                    static_assert(op == Op::sum);
                    return linalg::sum<T>(x);
                }
            };
            return k <= 512 ? run() : compute(run);
        };
        if (packed) {
            const VectorView<T> x{static_cast<const T*>(a.data()), k};
            if (out && (memory::overlaps(x, dst) || memory::overlaps(y, dst))) return {};
            value = evaluate(x, y);
        } else {
            const auto x = borrow<const T>(args[0]);
            if (out && memory::overlaps(x.storage(), dst)) return {};
            if constexpr (binary) {
                const auto other = borrow<const T>(args[1]);
                if (out && memory::overlaps(other.storage(), dst)) return {};
                value = evaluate(x, other);
            } else
                value = evaluate(x, y);
        }
        if (!out) {
            if constexpr (Typed || ComplexScalar<T>)
                return typed_scalar_result(value);
            else
                return py::float_(static_cast<double>(value));
        }
        dst[0] = value;
        return py::reinterpret_borrow<py::object>(out);
    }
}

template <Op op, bool ComplexDomain = false>
void bind_product(py::module_ m, const char* name, const char* parameters) {
    fastcall<tensor::arity(op)>(m, name, parameters, [](PyObject* const* args, PyObject* out) {
        using D = std::conditional_t<ComplexDomain, Complex<double>, double>;
        using F = std::conditional_t<ComplexDomain, Complex<float>, float>;
        if (auto v = direct<op, D>(args, out)) return v;
        return direct<op, F>(args, out);
    });
}
template <Op op> void tensor_product(py::module_ m, const char* name) {
    fastcall<2>(m, name, "a, b, *, device=None, out=None", [](PyObject* const* args, PyObject* out) {
        if (auto v = direct<op, double, true>(args, out)) return v;
        if (auto v = direct<op, float, true>(args, out)) return v;
        if (auto v = direct<op, Complex<double>, true>(args, out)) return v;
        return direct<op, Complex<float>, true>(args, out);
    });
}

} // namespace

void bind_factorization(py::module_ m);
void bind_orthogonal(py::module_ m);

void bind_linalg(py::module_ m) {
    bind_factorization(m);
    bind_orthogonal(m);
    m.def("gemm_backend", &radix::linalg::gemm_backend);
    bind_product<Op::sum>(m, "sum", "x, *, device=None, out=None");
    bind_product<Op::mean>(m, "mean", "x, *, device=None, out=None");
    bind_product<Op::norm>(m, "norm", "x, *, device=None, out=None");
    bind_product<Op::dot>(m, "dot", "a, b, *, device=None, out=None");
    bind_product<Op::matvec>(m, "matvec", "a, x, *, device=None, out=None");
    bind_product<Op::vecmat>(m, "vecmat", "x, a, *, device=None, out=None");
    bind_product<Op::matmul>(m, "matmul", "a, b, *, device=None, out=None");
}

void bind_complex_products(py::module_ m) {
    bind_product<Op::dot, true>(m, "dot", "x, y, *, device=None, out=None");
    bind_product<Op::vdot, true>(m, "vdot", "x, y, *, device=None, out=None");
    bind_product<Op::matvec, true>(m, "matvec", "x, y, *, device=None, out=None");
    bind_product<Op::vecmat, true>(m, "vecmat", "x, y, *, device=None, out=None");
    bind_product<Op::matmul, true>(m, "matmul", "x, y, *, device=None, out=None");
}

void bind_tensor_products(py::module_ m) {
    tensor_product<Op::dot>(m, "dot");
    tensor_product<Op::vdot>(m, "vdot");
    tensor_product<Op::matvec>(m, "matvec");
    tensor_product<Op::vecmat>(m, "vecmat");
    tensor_product<Op::matmul>(m, "matmul");
}
