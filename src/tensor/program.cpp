#include <radix/tensor.hpp>

namespace radix::tensor {

template<Scalar T>
void evaluate(const Program& p, std::span<const ArrayView<const T>> src, ArrayView<T> dst) {
    for (const auto& v : src) detail::check_overlap(dst,v);
    auto ctx = execution::current_context();
    ctx.device = -1;
    const auto result = execute<T>(p,src,ctx);
    if (result.shape()!=dst.shape()) throw ShapeError("incorrect elementwise output dimensions");
    transform_into(dst,[](T v) { return v; },result.view());
}

#define RADIX_EVAL(T) template void evaluate<T>(const Program&, std::span<const ArrayView<const T>>, ArrayView<T>)
RADIX_EVAL(float);
RADIX_EVAL(double);
RADIX_EVAL(Complex<float>);
RADIX_EVAL(Complex<double>);
#undef RADIX_EVAL
}  // namespace radix::tensor
