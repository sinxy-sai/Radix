#include <radix/linalg.hpp>
#include "numeric/accumulator.hpp"

namespace radix::linalg {

template<Real T>
T dot(ArrayView<const T> a, ArrayView<const T> b) {
    if (a.size()!=b.size()) throw ShapeError("dot requires equal lengths");
    if (a.contiguous() && b.contiguous())
        return dot<T>(VectorView<T>{a.data(),a.size()},VectorView<T>{b.data(),b.size()});
    return numeric::products<T>(a.size(),[&](std::size_t i){return std::pair{a.flat(i),b.flat(i)};});
}

namespace {
template<Real T>
Array<T> product(const ArrayView<const T>& a, const ArrayView<const T>& b, bool vector) {
    if (a.rank()!=2 || b.rank()!=(vector ? 1u : 2u) || a.shape()[1]!=b.shape()[0])
        throw ShapeError("incompatible product dimensions");
    const auto m=a.shape()[0], k=a.shape()[1], n=vector ? 1 : b.shape()[1];
    Array<T> result(vector ? Shape{m} : Shape{m,n});
    if (!result.size()) return result;
    if (a.contiguous() && b.contiguous()) {
        const MatrixView<T> left({a.data(),a.size()},m,k);
        const VectorView<T> right{b.data(),b.size()};
        if (vector) {
            auto y=matvec<T>(left,right);
            std::copy_n(y.data(),m,result.data());
        } else {
            auto y=matmul<T>(left,MatrixView<T>(right,k,n));
            std::copy_n(y.data(),result.size(),result.data());
        }
        return result;
    }
    // Use the same certified accumulation and exact replay on the original
    // input views. No panel-sized copy is required to revisit a term.
    const auto col_step=vector ? 0 : b.strides()[1];
    for (std::size_t i=0; i<m; ++i) for (std::size_t j=0; j<n; ++j) {
        result.data()[i*n+j]=numeric::products<T>(k,[&](std::ptrdiff_t p) {
            return std::pair{a.data()[std::ptrdiff_t(i)*a.strides()[0]+p*a.strides()[1]],
                              b.data()[p*b.strides()[0]+std::ptrdiff_t(j)*col_step]};
        });
    }
    return result;
}
}  // namespace

template<Real T>
Array<T> matvec(ArrayView<const T> a, ArrayView<const T> b) { return product(a,b,true); }
template<Real T>
Array<T> matmul(ArrayView<const T> a, ArrayView<const T> b) { return product(a,b,false); }

#define RADIX_VIEWS(T) \
template T dot(ArrayView<const T>, ArrayView<const T>); \
template Array<T> matvec(ArrayView<const T>, ArrayView<const T>); \
template Array<T> matmul(ArrayView<const T>, ArrayView<const T>)
RADIX_VIEWS(float);
RADIX_VIEWS(double);
#undef RADIX_VIEWS
}  // namespace radix::linalg
