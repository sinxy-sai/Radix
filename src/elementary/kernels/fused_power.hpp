#pragma once

#include "core/backend/tables/fused_tables.hpp"
#include "log_kernel.hpp"
#include <array>
#include <cstdint>

namespace radix::backend::grid {

// The FMA first pass keeps a possibly unnormalized correction. Round
// two endpoints in parallel, without constructing the ULP of the result.
// accuracy/bounds.py includes rounding the correction itself in the budget.
template<class V>
struct Endpoints { V lower, upper; };

inline constexpr double log_guard = 0x1p-49;
inline constexpr double exp_guard = 0x1p-67;
inline constexpr double pow_guard = 0x1p-48;
inline constexpr double pow_floor = 0x1p-19;
inline constexpr double relative_floor = 0x1p-28;
inline constexpr double direct_limit = 0x1p-8;
inline constexpr double direct_guard = 0x1p-65;

template<class Ops, class V>
RADIX_KERNEL_INLINE Endpoints<V> enclose(math::Split<V> value, V weight, double guard) noexcept {
    return {value.hi + Ops::madd(weight, V{-guard}, value.lo),
            value.hi + Ops::madd(weight, V{guard}, value.lo)};
}

// Keep both words of a cell on the same cache line for scalar and AVX2 loads.
template<std::size_t N>
constexpr auto interleave(const double (&head)[N], const double (&tail)[N]) noexcept {
    std::array<double, 2*N> words{};
    for (std::size_t i = 0; i < N; ++i) {
        words[2*i] = head[i];
        words[2*i+1] = tail[i];
    }
    return words;
}

alignas(64) inline constexpr auto log_words = interleave(packed, tails);
alignas(64) inline constexpr auto power_words = interleave(powers, errors);

inline constexpr unsigned log_shift = 52 - 10;
inline constexpr std::uint64_t log_mask = (std::uint64_t{1} << 43) - 1;
inline constexpr std::uint64_t scaled_one = std::uint64_t{1023 - 10} << 52;
inline constexpr double high = packed[1023] - 512.;
inline constexpr double low = tails[1023];

// The integer part j of packed[i] gives an exact FMA remainder
// r = j*m/1024 - 1. k*high and the log head share the 2^-40 grid.
template<class V>
struct Log {
    math::Split<V> value;
    V square;
};

template<class Ops, class V>
RADIX_KERNEL_INLINE Log<V> series(V r, V base, V extra) noexcept {
    const V z = r*r;
    const auto a = math::fast_sum(base, r);
    constexpr double c[]{-1./2, 1./3, -1./4, 1./5, -1./6, 1./7};
    const V correction = Ops::madd(z, math::polynomial<Ops>(c, r), extra + a.lo);
    return {{a.hi, correction}, z};
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Log<V> logarithm(V k, V scaled, V j, V head, V tail) noexcept {
    return series<Ops>(Ops::madd(scaled, j, V{-1.}), Ops::madd(k, V{high}, head),
                       Ops::madd(k, V{low}, tail));
}

// Do not normalize the pair before changing base. The product
// residual and the scaled correction feed the same endpoint test.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE math::Split<V> convert(math::Split<V> v) noexcept {
    if constexpr (Kernel == Op::log2 || Kernel == Op::log10) {
        constexpr bool two = Kernel == Op::log2;
        const V h{two ? exp_constants::inv_ln2 : 0x1.bcb7b1526e50ep-2};
        const V t{two ? 0x1.777d0ffda0d24p-56 : 0x1.95355baaafad3p-57};
        const V p = v.hi*h;
        const V error = Ops::madd(v.hi, t, Ops::residual(v.hi, h, p));
        return {p, Ops::madd(v.lo, h, error)};
    } else {
        return v;
    }
}

// Near zero 1+x may lose the entire argument. Recover the quadratic
// correction from the FMA and use a relative guard on the cubic tail.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Endpoints<V> direct(V x) noexcept {
    constexpr bool minus = Kernel == Op::expm1;
    constexpr double log_c[]{1./3, -1./4, 1./5, -1./6, 1./7, -1./8};
    constexpr double exp_c[]{1./6, 1./24, 1./120, 1./720, 1./5040, 1./40320};
    auto v = math::add_product<Ops>(x, x, x * (minus ? .5 : -.5));
    const V p = math::polynomial<Ops>(minus ? exp_c : log_c, x);
    v.lo = Ops::madd(x*(x*x), p, v.lo);
    return enclose<Ops>(convert<Kernel, Ops>(v), x, direct_guard);
}

template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Endpoints<V> finish_log(Log<V> l, V magnitude) noexcept {
    const V weight = Ops::madd(magnitude, V{relative_floor}, l.square);
    return enclose<Ops>(convert<Kernel, Ops>(l.value), weight, log_guard);
}

inline constexpr unsigned exp_bits = 9;
inline constexpr double steps = 512 * exp_constants::inv_ln2;

template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE math::Split<V> reduce(V x, V n, V tail) noexcept {
    if constexpr (Kernel == Op::exp2) {
        const V d = x - n * 0x1p-9;
        const V ln{constants::ln2<double>};
        const V a = d * ln;
        return {a, Ops::madd(d, V{0x1.abc9e3b39803fp-56}, Ops::residual(d, ln, a))};
    } else {
        const V a = Ops::madd(n, V{-step_hi}, x);
        if constexpr (Kernel == Op::pow) return {a, Ops::madd(n, V{-step_lo}, tail)};
        else return {a, n * (-step_lo)};
    }
}

template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Endpoints<V> finish_exp(math::Split<V> value, V weight) noexcept {
    if constexpr (Kernel == Op::pow)
        return enclose<Ops>(value, weight, pow_guard);
    else
        return {value.hi + (value.lo - exp_guard), value.hi + (value.lo + exp_guard)};
}

// Preserve the linear term exactly to first order. Only the nonlinear
// part needs the rounded remainder. Subtract 2^-k after recovering the
// FMA residual, including in the cells immediately adjacent to zero.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE math::Split<V> reconstruct(math::Split<V> r, V h, V t, V inverse) noexcept {
    const auto a = math::add_product<Ops>(h, h, r.hi);
    const V d = Kernel == Op::exp2 ? r.hi : r.hi + r.lo;
    const V z = d*d;
    const V p = Ops::madd(d, V{1./6}, V{.5});
    const V q = Ops::madd(d, V{1./120}, V{1./24});
    const V small = Ops::madd(z, Ops::madd(z, q, p), r.lo);
    const V b = Ops::madd(h, small, Ops::madd(t, d, t));
    if constexpr (Kernel == Op::expm1) {
        const auto s = math::sum(a.hi, V{0.} - inverse);
        return {s.hi, (s.lo + a.lo) + b};
    } else {
        return {a.hi, a.lo + b};
    }
}

}  // namespace radix::backend::grid
