#include "predicates.hpp"
#include "core/backend/elementwise.hpp"
#include <radix/arithmetic/predicates.hpp>

namespace radix::arithmetic {
namespace detail {
using backend::Op;
constexpr std::byte byte(bool x) noexcept {
    return static_cast<std::byte>(x);
}

template <Scalar T> static void compare_block(Op op, VectorView<T> x, VectorView<T> y, MaskOutput out) {
    const auto n = out.size();
    std::size_t start = 0;
#ifdef RADIX_HAS_AVX2
    if constexpr (Real<T>) {
        const auto path = backend::select(op, sizeof(T) * 8, n, x.size() != n || y.size() != n);
#ifdef RADIX_HAS_AVX512
        if (path == backend::Kernel::avx512) start = compare512(op, x, y, out);
#endif
        if (path == backend::Kernel::avx2) start = compare256(op, x, y, out);
    }
#endif
    auto unary = [&](auto fn) {
        for (std::size_t i = start; i < n; ++i) out[i] = byte(fn(x[i]));
    };
    auto binary = [&](auto fn) {
        for (std::size_t i = start; i < n; ++i)
            out[i] = byte(fn(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]));
    };
    switch (op) {
        case Op::isfinite:
            return unary([](T a) { return arithmetic::isfinite(a); });
        case Op::isinf:
            return unary([](T a) { return arithmetic::isinf(a); });
        case Op::isnan:
            return unary([](T a) { return arithmetic::isnan(a); });
        case Op::equal:
            return binary([](T a, T b) { return arithmetic::equal(a, b); });
        case Op::not_equal:
            return binary([](T a, T b) { return arithmetic::not_equal(a, b); });
        default:
            break;
    }
    if constexpr (Real<T>) {
        switch (op) {
            case Op::signbit:
                return unary([](T a) { return arithmetic::signbit(a); });
            case Op::less:
                return binary([](T a, T b) { return arithmetic::less(a, b); });
            case Op::less_equal:
                return binary([](T a, T b) { return arithmetic::less_equal(a, b); });
            case Op::greater:
                return binary([](T a, T b) { return arithmetic::greater(a, b); });
            case Op::greater_equal:
                return binary([](T a, T b) { return arithmetic::greater_equal(a, b); });
            default:
                break;
        }
    }
    throw ShapeError("invalid predicate");
}

template <Scalar T> void compare(Op op, VectorView<T> x, VectorView<T> y, MaskOutput out) {
    const auto n = backend::broadcast_size(x.size(), y.size());
    if (n != out.size()) throw ShapeError("incorrect predicate output length");
    if (memory::overlaps(x, out) || memory::overlaps(y, out))
        throw ShapeError("predicate output overlaps input");
    execution::detail::for_blocks(
        n, execution::Work::streaming, [op](auto a, auto b, auto dst) { compare_block(op, a, b, dst); }, x, y,
        out);
}

static void logical_block(Op op, MaskInput x, MaskInput y, MaskOutput out) {
    const auto n = out.size();
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (backend::select(op, 32, n) == backend::Kernel::avx2) i = logical256(op, x, y, out);
#endif
    for (; i < n; ++i) {
        const bool a = x[x.size() == 1 ? 0 : i] != std::byte{};
        const bool b = y[y.size() == 1 ? 0 : i] != std::byte{};
        out[i] = byte(op == Op::logical_and   ? a && b
                      : op == Op::logical_or  ? a || b
                      : op == Op::logical_xor ? a != b
                                              : !a);
    }
}

void logical(Op op, MaskInput x, MaskInput y, MaskOutput out) {
    const auto n = backend::broadcast_size(x.size(), y.size());
    if (n != out.size()) throw ShapeError("incorrect logical output length");
    for (auto v : {x, y})
        if (memory::overlaps(v, out) && (v.data() != out.data() || v.size() != n))
            throw ShapeError("partially overlapping logical output");
    execution::detail::for_blocks(
        n, execution::Work::streaming, [op](auto a, auto b, auto dst) { logical_block(op, a, b, dst); }, x, y,
        out);
}

template <Scalar T>
static void select_block(MaskInput mask, VectorView<T> x, VectorView<T> y, std::span<T> out) {
    const auto n = out.size();
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if constexpr (Real<T>) {
        const bool broadcast = mask.size() != n || x.size() != n || y.size() != n;
        const auto path = backend::select(Op::where, sizeof(T) * 8, n, broadcast);
#ifdef RADIX_HAS_AVX512
        if (path == backend::Kernel::avx512) i = select512(mask, x, y, out);
#endif
        if (path == backend::Kernel::avx2) i = select256(mask, x, y, out);
    }
#endif
    for (; i < n; ++i)
        out[i] = mask[mask.size() == 1 ? 0 : i] != std::byte{} ? x[x.size() == 1 ? 0 : i]
                                                               : y[y.size() == 1 ? 0 : i];
}

template <Scalar T> void select(MaskInput mask, VectorView<T> x, VectorView<T> y, std::span<T> out) {
    const auto n = backend::broadcast_size(mask.size(), backend::broadcast_size(x.size(), y.size()));
    if (n != out.size()) throw ShapeError("incorrect selection output length");
    if (memory::overlaps(mask, out)) throw ShapeError("selection output overlaps mask");
    for (auto v : {x, y})
        if (memory::overlaps(v, out) && (v.data() != out.data() || v.size() != n))
            throw ShapeError("partially overlapping selection output");
    execution::detail::for_blocks(n, execution::Work::streaming, select_block<T>, mask, x, y, out);
}

#define RADIX_PREDICATES(T)                                                                                  \
    template void compare(Op, VectorView<T>, VectorView<T>, MaskOutput);                                     \
    template void select(MaskInput, VectorView<T>, VectorView<T>, std::span<T>)
RADIX_PREDICATES(float);
RADIX_PREDICATES(double);
RADIX_PREDICATES(Complex<float>);
RADIX_PREDICATES(Complex<double>);
#undef RADIX_PREDICATES
} // namespace detail
using memory::detail::BufferAccess;

#define RADIX_CLASSIFY(Concept, Name)                                                                        \
    template <Concept T> void Name##_into(VectorView<T> x, std::span<Mask> out) {                            \
        detail::compare(backend::Op::Name, x, x, std::as_writable_bytes(out));                               \
    }                                                                                                        \
    template <Concept T> Buffer<Mask> Name(VectorView<T> x) {                                                \
        auto out = BufferAccess::output<Mask>(x.size());                                                     \
        Name##_into(x, out.span());                                                                          \
        return out;                                                                                          \
    }

#define RADIX_COMPARE(Concept, Name)                                                                         \
    template <Concept T> void Name##_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out) {           \
        detail::compare(backend::Op::Name, x, y, std::as_writable_bytes(out));                               \
    }                                                                                                        \
    template <Concept T> Buffer<Mask> Name(VectorView<T> x, VectorView<T> y) {                               \
        auto out = BufferAccess::output<Mask>(backend::broadcast_size(x.size(), y.size()));                  \
        Name##_into(x, y, out.span());                                                                       \
        return out;                                                                                          \
    }

RADIX_CLASSIFY(Scalar, isfinite)
RADIX_CLASSIFY(Scalar, isinf)
RADIX_CLASSIFY(Scalar, isnan)
RADIX_CLASSIFY(Real, signbit)
RADIX_COMPARE(Scalar, equal)
RADIX_COMPARE(Scalar, not_equal)
RADIX_COMPARE(Real, less)
RADIX_COMPARE(Real, less_equal)
RADIX_COMPARE(Real, greater)
RADIX_COMPARE(Real, greater_equal)
#undef RADIX_CLASSIFY
#undef RADIX_COMPARE

#define RADIX_LOGICAL(Name)                                                                                  \
    void Name##_into(VectorView<Mask> x, VectorView<Mask> y, std::span<Mask> out) {                          \
        detail::logical(backend::Op::Name, std::as_bytes(x), std::as_bytes(y), std::as_writable_bytes(out)); \
    }                                                                                                        \
    Buffer<Mask> Name(VectorView<Mask> x, VectorView<Mask> y) {                                              \
        auto out = BufferAccess::output<Mask>(backend::broadcast_size(x.size(), y.size()));                  \
        Name##_into(x, y, out.span());                                                                       \
        return out;                                                                                          \
    }
RADIX_LOGICAL(logical_and)
RADIX_LOGICAL(logical_or)
RADIX_LOGICAL(logical_xor)
#undef RADIX_LOGICAL

void logical_not_into(VectorView<Mask> x, std::span<Mask> out) {
    detail::logical(backend::Op::logical_not, std::as_bytes(x), std::as_bytes(x),
                    std::as_writable_bytes(out));
}
Buffer<Mask> logical_not(VectorView<Mask> x) {
    auto out = BufferAccess::output<Mask>(x.size());
    logical_not_into(x, out.span());
    return out;
}

template <Scalar T>
void where_into(VectorView<Mask> mask, VectorView<T> x, VectorView<T> y, std::span<T> out) {
    detail::select(std::as_bytes(mask), x, y, out);
}
template <Scalar T> Buffer<T> where(VectorView<Mask> mask, VectorView<T> x, VectorView<T> y) {
    const auto n = backend::broadcast_size(mask.size(), backend::broadcast_size(x.size(), y.size()));
    auto out = BufferAccess::output<T>(n);
    where_into(mask, x, y, out.span());
    return out;
}

#define RADIX_DECLARE_UNARY(T, Name)                                                                         \
    template Buffer<Mask> Name(VectorView<T>);                                                               \
    template void Name##_into(VectorView<T>, std::span<Mask>)
#define RADIX_DECLARE_BINARY(T, Name)                                                                        \
    template Buffer<Mask> Name(VectorView<T>, VectorView<T>);                                                \
    template void Name##_into(VectorView<T>, VectorView<T>, std::span<Mask>)
#define RADIX_DECLARE_SCALAR(T)                                                                              \
    RADIX_DECLARE_UNARY(T, isfinite);                                                                        \
    RADIX_DECLARE_UNARY(T, isinf);                                                                           \
    RADIX_DECLARE_UNARY(T, isnan);                                                                           \
    RADIX_DECLARE_BINARY(T, equal);                                                                          \
    RADIX_DECLARE_BINARY(T, not_equal);                                                                      \
    template Buffer<T> where(VectorView<Mask>, VectorView<T>, VectorView<T>);                                \
    template void where_into(VectorView<Mask>, VectorView<T>, VectorView<T>, std::span<T>)
#define RADIX_DECLARE_REAL(T)                                                                                \
    RADIX_DECLARE_SCALAR(T);                                                                                 \
    RADIX_DECLARE_UNARY(T, signbit);                                                                         \
    RADIX_DECLARE_BINARY(T, less);                                                                           \
    RADIX_DECLARE_BINARY(T, less_equal);                                                                     \
    RADIX_DECLARE_BINARY(T, greater);                                                                        \
    RADIX_DECLARE_BINARY(T, greater_equal)
RADIX_DECLARE_REAL(float);
RADIX_DECLARE_REAL(double);
RADIX_DECLARE_SCALAR(Complex<float>);
RADIX_DECLARE_SCALAR(Complex<double>);
#undef RADIX_DECLARE_REAL
#undef RADIX_DECLARE_SCALAR
#undef RADIX_DECLARE_BINARY
#undef RADIX_DECLARE_UNARY

} // namespace radix::arithmetic
