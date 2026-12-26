#include <radix/tensor.hpp>
#include "numeric/accumulator.hpp"

namespace radix::tensor {
namespace {

template<Real T, class X, class Y>
Complex<T> inner(std::size_t n, X x, Y y, bool conjugate) {
    const auto terms = memory::checked_product(n, 2);
    // Accumulate the exact component products separately. The standard
    // complex product rounds intermediate real and imaginary terms early.
    auto real = [&](std::size_t i) {
        const auto a = x(i/2), b = y(i/2);
        return i % 2 ? std::pair{conjugate ? a.imag() : -a.imag(), b.imag()}
                     : std::pair{a.real(), b.real()};
    };
    auto imag = [&](std::size_t i) {
        const auto a = x(i/2), b = y(i/2);
        return i % 2 ? std::pair{conjugate ? -a.imag() : a.imag(), b.real()}
                     : std::pair{a.real(), b.imag()};
    };
    return {numeric::products<T>(terms, real), numeric::products<T>(terms, imag)};
}

}  // namespace

template<Real T>
Complex<T> dot(VectorView<Complex<T>> a, VectorView<Complex<T>> b, bool conjugate) {
    if (a.size() != b.size()) throw ShapeError("complex vector length mismatch");
    return inner<T>(a.size(), [&](auto i){ return a[i]; }, [&](auto i){ return b[i]; }, conjugate);
}

template<Real T>
Complex<T> dot(ArrayView<const Complex<T>> a, ArrayView<const Complex<T>> b, bool conjugate) {
    if (a.size()!=b.size()) throw ShapeError("complex vector length mismatch");
    return inner<T>(a.size(),[&](auto i){return a.flat(i);},[&](auto i){return b.flat(i);},conjugate);
}

template<Real T>
void matmul(ArrayView<const Complex<T>> a, ArrayView<const Complex<T>> b, ArrayView<Complex<T>> dst) {
    if (a.rank() != 2 || b.rank() != 2 || a.shape()[1] != b.shape()[0] ||
        dst.shape() != Shape{a.shape()[0], b.shape()[1]} || !dst.contiguous())
        throw ShapeError("complex matrix dimensions do not agree");
    if (dst.data() && (dst.data() == a.data() || dst.data() == b.data()))
        throw ShapeError("matrix output aliases input");
    detail::check_overlap(dst, a);
    detail::check_overlap(dst, b);
    const auto m = a.shape()[0], n = b.shape()[1], k = a.shape()[1];
    const auto ctx = execution::current_context();
    const auto work = dst.size() > SIZE_MAX / std::max<std::size_t>(k, 1) ? SIZE_MAX : dst.size() * k;
    const auto schedule = ctx.schedule(work, m, 2 * sizeof(Complex<T>), execution::Work::arithmetic);
    execution::parallel_for(m, schedule.workers, [&](std::size_t i) {
        for (std::size_t j = 0; j < n; ++j) {
            dst.data()[i*n+j] = inner<T>(k,
                [&](auto p) { return a.data()[std::ptrdiff_t(i)*a.strides()[0]+std::ptrdiff_t(p)*a.strides()[1]]; },
                [&](auto p) { return b.data()[std::ptrdiff_t(p)*b.strides()[0]+std::ptrdiff_t(j)*b.strides()[1]]; }, false);
        }
    });
}

#define RADIX_COMPLEX(T)                                                                      \
template Complex<T> dot(ArrayView<const Complex<T>>, ArrayView<const Complex<T>>, bool);       \
template Complex<T> dot(VectorView<Complex<T>>, VectorView<Complex<T>>, bool);                  \
template void matmul<T>(ArrayView<const Complex<T>>, ArrayView<const Complex<T>>, ArrayView<Complex<T>>)
RADIX_COMPLEX(float);
RADIX_COMPLEX(double);
#undef RADIX_COMPLEX

}  // namespace radix::tensor
