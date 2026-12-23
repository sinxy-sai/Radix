#pragma once

// MSVC otherwise emits out-of-line calls and spills the high/low pairs
// between individual polynomial steps in Release builds.
#if defined(_MSC_VER) && defined(NDEBUG)
#define RADIX_KERNEL_INLINE __forceinline
#else
#define RADIX_KERNEL_INLINE inline
#endif

// Keep long, rarely taken refinements out of the hot call frame.
#if defined(_MSC_VER)
#define RADIX_COLD __declspec(noinline)
#elif defined(__GNUC__)
#define RADIX_COLD __attribute__((noinline, cold))
#else
#define RADIX_COLD
#endif

namespace radix::backend::math {

// Adding this to a bounded step rounds to a nearby integer. In binary64
// the low bits retain the quadrant or table index, even for negative steps.
inline constexpr double rounding_bias = 0x1.8p52;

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

// Requires |a| >= |b|, or exact addition and recovery of b.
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
    static constexpr bool fused = false;

    template<class V>
    static RADIX_KERNEL_INLINE V madd(const V& a, const V& b, const V& c) noexcept {
        return a * b + c;
    }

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

// Leave the rounded product on the short path. Polynomial tails can start
// on it without waiting for the residual or a second rounding.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> raw_product(const Split<V>& a, const Split<V>& b) noexcept {
    const V p = a.hi * b.hi;
    const V e = Ops::residual(a.hi, b.hi, p) + (a.hi * b.lo + a.lo * b.hi);
    return {p, e};
}

template<class Ops = Portable, class V>
RADIX_KERNEL_INLINE Split<V> multiply(const Split<V>& a, const Split<V>& b) noexcept {
    const auto p = raw_product<Ops>(a, b);
    return fast_sum(p.hi, p.lo);
}

// Used where subtracting the leading sum from c is exact (including c=0).
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> add_product(const V& c, const V& a, const V& b) noexcept {
    if constexpr (Ops::fused) {
        const V hi = Ops::madd(a, b, c);
        return {hi, Ops::madd(a, b, c - hi)};
    } else {
        const V p = a * b;
        const auto s = fast_sum(c, p);
        return {s.hi, s.lo + Ops::residual(a, b, p)};
    }
}

}  // namespace radix::backend::math
