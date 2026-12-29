#include <radix/arithmetic.hpp>

#include "core/backend/complex.hpp"
#include "core/backend/simd/features.hpp"
#include "kernels/complex.hpp"

namespace radix::arithmetic {
namespace {

#ifdef RADIX_HAS_AVX2
bool simd(std::size_t n) noexcept {
    return n >= 8 && backend::use_avx2();
}
#endif

template <ComplexScalar T> VectorView<typename T::value_type> parts(VectorView<T> x) {
    return {reinterpret_cast<const typename T::value_type*>(x.data()), 2 * x.size()};
}
template <ComplexScalar T> std::span<typename T::value_type> parts(std::span<T> x) {
    return {reinterpret_cast<typename T::value_type*>(x.data()), 2 * x.size()};
}

template <bool Imaginary, ComplexScalar T>
void component(VectorView<T> x, std::span<typename T::value_type> out) {
    backend::check_complex(x, out);
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (simd(x.size())) i = detail::extract256(x.data(), out.data(), x.size(), Imaginary);
#endif
    for (; i < x.size(); ++i) out[i] = Imaginary ? x[i].imag() : x[i].real();
}

template <backend::Op Op, ComplexScalar T>
std::size_t binary_prefix([[maybe_unused]] VectorView<T> a, [[maybe_unused]] VectorView<T> b,
                          [[maybe_unused]] std::span<T> out) noexcept {
#ifdef RADIX_HAS_AVX512
    if (out.size() >= 32 && backend::use_avx512()) return detail::binary512<Op>(a, b, out);
#endif
#ifdef RADIX_HAS_AVX2
    if (simd(out.size())) return detail::binary256<Op>(a, b, out);
#endif
    return 0;
}

template <bool Subtract, ComplexScalar T> void combine(VectorView<T> a, VectorView<T> b, std::span<T> out) {
    backend::check_complex(a, b, out);
    if (a.size() == b.size()) {
        if constexpr (Subtract)
            return subtract_into(parts(a), parts(b), parts(out));
        else
            return add_into(parts(a), parts(b), parts(out));
    }
    constexpr auto op = Subtract ? backend::Op::subtract : backend::Op::add;
    auto i = binary_prefix<op>(a, b, out);
    for (; i < out.size(); ++i) {
        const T x = a.size() == 1 ? a[0] : a[i], y = b.size() == 1 ? b[0] : b[i];
        out[i] = Subtract ? x - y : x + y;
    }
}

} // namespace

template <ComplexScalar T> void add_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    combine<false>(x, y, out);
}
template <ComplexScalar T> void subtract_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    combine<true>(x, y, out);
}
template <ComplexScalar T> void negate_into(VectorView<T> x, std::span<T> out) {
    backend::check_complex(x, out);
    negate_into(parts(x), parts(out));
}
template <ComplexScalar T> void conj_into(VectorView<T> x, std::span<T> out) {
    backend::check_complex(x, out);
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (simd(x.size())) i = detail::conjugate256(x.data(), out.data(), x.size());
#endif
    for (; i < x.size(); ++i) out[i] = std::conj(x[i]);
}
template <ComplexScalar T> void real_into(VectorView<T> x, std::span<typename T::value_type> out) {
    component<false>(x, out);
}
template <ComplexScalar T> void imag_into(VectorView<T> x, std::span<typename T::value_type> out) {
    component<true>(x, out);
}

namespace {
template <backend::Op Kind, ComplexScalar T>
void product(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    backend::check_complex(x, y, out);
    backend::complex_blocks(out.size(), 8192, [&](std::size_t first, std::size_t count) {
        auto i = first;
#ifdef RADIX_HAS_AVX512
        if (count >= 16 && backend::use_avx512()) i = detail::precise512<Kind>(x, y, out, first, count);
#endif
#ifdef RADIX_HAS_FMA
        if (i + 4 <= first + count && backend::use_fma())
            i = detail::precise256<Kind>(x, y, out, i, first + count - i);
#endif
        for (; i < first + count; ++i) {
            const auto a = x[x.size() == 1 ? 0 : i], b = y[y.size() == 1 ? 0 : i];
            if constexpr (Kind == backend::Op::multiply)
                out[i] = multiply(a, b);
            else
                out[i] = divide(a, b);
        }
    });
}
} // namespace
template <ComplexScalar T> void multiply_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    product<backend::Op::multiply>(x, y, out);
}

template <ComplexScalar T> void divide_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    product<backend::Op::divide>(x, y, out);
}

RADIX_COMPLEX_UNARY(negate);
RADIX_COMPLEX_UNARY(conj);
RADIX_COMPONENT(real);
RADIX_COMPONENT(imag);
RADIX_COMPLEX_BINARY(add);
RADIX_COMPLEX_BINARY(subtract);
RADIX_COMPLEX_BINARY(multiply);
RADIX_COMPLEX_BINARY(divide);
} // namespace radix::arithmetic
