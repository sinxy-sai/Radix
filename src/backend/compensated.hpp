#pragma once

// MSVC otherwise emits out-of-line calls and spills the high/low pairs
// between individual polynomial steps in Release builds.
#if defined(_MSC_VER) && defined(NDEBUG)
#define RADIX_KERNEL_INLINE __forceinline
#else
#define RADIX_KERNEL_INLINE inline
#endif

namespace radix::backend::math {

// Both scalar doubles and AVX2 lanes use this evaluation order. Reassociation
// and implicit contraction would erase the residuals below.
template<class V>
struct Split {
    V hi, lo;
};

template<class V>
inline Split<V> sum(const V& a, const V& b) noexcept {
    const V s = a + b;
    const V v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

// Requires |a| >= |b|.
template<class V>
inline Split<V> fast_sum(const V& a, const V& b) noexcept {
    const V s = a + b;
    return {s, b - (s - a)};
}

// Dekker splitting. Callers reduce the arguments before multiplying, so
// the intermediate product by 2^27+1 cannot overflow.
template<class V>
inline V leading(const V& x) noexcept {
    const V t = x * 0x1.0000002p27;
    return t - (t - x);
}

template<class V>
RADIX_KERNEL_INLINE V product_error(const V& a, const V& b, const V& product) noexcept {
    const V ah = leading(a), bh = leading(b);
    const V al = a - ah, bl = b - bh;
    return (((ah * bh - product) + ah * bl) + al * bh) + al * bl;
}

struct Portable {
    template<class V>
    static RADIX_KERNEL_INLINE V residual(const V& a, const V& b, const V& p) noexcept {
        return product_error(a, b, p);
    }

    // For division and square-root correction, x is close to a*b.
    template<class V>
    static RADIX_KERNEL_INLINE V difference(const V& x, const V& a, const V& b) noexcept {
        const V p = a * b;
        return (x - p) - product_error(a, b, p);
    }
};

template<class Ops = Portable, class V>
RADIX_KERNEL_INLINE Split<V> multiply(const Split<V>& a, const Split<V>& b) noexcept {
    const V p = a.hi * b.hi;
    const V e = Ops::residual(a.hi, b.hi, p) + (a.hi * b.lo + a.lo * b.hi);
    return fast_sum(p, e);
}

}  // namespace radix::backend::math
