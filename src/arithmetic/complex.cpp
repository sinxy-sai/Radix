#include <radix/arithmetic.hpp>

#include "core/backend/complex.hpp"
#include "core/backend/simd/features.hpp"
#include "kernels/complex.hpp"
#include "core/numeric/accumulator.hpp"

namespace radix::arithmetic {
namespace {

#ifdef RADIX_HAS_AVX2
bool simd(std::size_t n) noexcept {
    return n >= 8 && execution::current_context().simd != execution::Simd::scalar && backend::avx2_enabled();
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

template <ComplexScalar T> RADIX_COLD T overflow_product(T x, T y) noexcept {
    using R = typename T::value_type;
    // Finite operands can have overflowing diagonal products that
    // cancel. Reconstruct both components before rounding either one.
    numeric::ExactSum<R> a, b;
    a.product(x.real(), y.real());
    a.product(-x.imag(), y.imag());
    b.product(x.real(), y.imag());
    b.product(x.imag(), y.real());
    return {a.rounded(), b.rounded()};
}

} // namespace

template <ComplexScalar T> T add(T x, T y) noexcept {
    return x + y;
}
template <ComplexScalar T> T subtract(T x, T y) noexcept {
    return x - y;
}
template <ComplexScalar T> T negate(T x) noexcept {
    return -x;
}
template <ComplexScalar T> T conj(T x) noexcept {
    return std::conj(x);
}
template <ComplexScalar T> typename T::value_type real(T x) noexcept {
    return x.real();
}
template <ComplexScalar T> typename T::value_type imag(T x) noexcept {
    return x.imag();
}

template <ComplexScalar T> T multiply(T x, T y) noexcept {
    const auto z = x * y;
    if (arithmetic::isfinite(z) || !arithmetic::isfinite(x) || !arithmetic::isfinite(y)) return z;
    return overflow_product(x, y);
}

template <ComplexScalar T> T divide(T x, T y) noexcept {
    return radix::detail::complex_divide(x, y);
}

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

template <ComplexScalar T> void multiply_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    backend::check_complex(x, y, out);
    auto i = binary_prefix<backend::Op::multiply>(x, y, out);
    for (; i < out.size(); ++i) out[i] = multiply<T>(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]);
}

template <ComplexScalar T> void divide_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    backend::check_complex(x, y, out);
    backend::complex_blocks(out.size(), 8192, [&](std::size_t first, std::size_t count) {
        auto i = first;
#ifdef RADIX_HAS_FMA
        if (count >= 4 && backend::use_fma()) i = detail::divide256(x, y, out, first, count);
#endif
        for (; i < first + count; ++i) out[i] = divide<T>(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]);
    });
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
