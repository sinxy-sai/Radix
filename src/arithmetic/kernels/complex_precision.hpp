#pragma once

#include "complex.hpp"
#include "core/numeric/complex.hpp"
#include <algorithm>
#include <array>

namespace radix::arithmetic::detail {

// Reuse the same error bounds for four and eight complex values.
// A failed lane is recomputed before storing to an aliased destination.
template <class L, backend::Op Kind, ComplexScalar T> struct ComplexPrecision {
    using C = typename L::Packet;
    using V = decltype(C::real);
    static constexpr bool division = Kind == backend::Op::divide;
    static_assert(division || Kind == backend::Op::multiply);
    static constexpr std::size_t width = sizeof(V) / sizeof(double);

    // Axis-aligned operands need just one operation per component.
    // When a numerator is exactly zero its sign can depend on both
    // products. Restore that sign before storing an aliased result.
    static RADIX_KERNEL_INLINE unsigned axis(C x, C y, C& value) noexcept {
        const auto a = x.real, b = x.imag, c = y.real, d = y.imag;
        const auto za = L::zeros(a), zb = L::zeros(b), zc = L::zeros(c);
        if constexpr (division) {
            value = {a / c, b / c};
            value.real = L::choose(za, a * c + b * d, value.real);
            value.imag = L::choose(zb, b * c - a * d, value.imag);
        } else {
            const auto u = a * c, v = b * c;
            value = {L::choose(L::either(za, zc), u - b * d, u), L::choose(L::either(zb, zc), v + a * d, v)};
        }
        return L::invalid_axis(a, b, c) | (division ? L::mask(zc) : 0);
    }

    static RADIX_KERNEL_INLINE numeric::Split<V> product(numeric::TwoProducts<V> t) noexcept {
        const auto r = L::fma(t.scale, V(0x1p-99), V(0x1p-1022));
        return {t.hi + (t.lo - r), t.hi + (t.lo + r)};
    }

    // Recover the actual error of RN(p+q). Both product tails are
    // exact FMAs when the rounded products are far from underflow.
    // TwoSum keeps both residues of the three-term correction. If
    // their sum is zero, adding delta.hi makes just one final rounding.
    // This covers exact midpoints as well as cancellation.
    static RADIX_KERNEL_INLINE numeric::Split<V> tighten(V a, V b, V c, V d, V s,
                                                         numeric::Split<V> range) noexcept {
        const V p = a * b, q = c * d, z = s - p;
        const V residual = (p - (s - z)) + (q - z);
        const auto tails = numeric::sum(L::error(a, b, p), L::error(c, d, q));
        const auto delta = numeric::sum(tails.hi, residual);
        const auto ok = L::exact_correction(p, q, tails.lo + delta.lo);
        const auto rounded = s + delta.hi;
        return {L::choose(ok, rounded, range.hi), L::choose(ok, rounded, range.lo)};
    }

    // A binary32 product is exact in binary64. If subtracting either
    // product from the rounded sum recovers the other one, FastTwoSum
    // (with the larger operand first) has zero error.
    static RADIX_KERNEL_INLINE unsigned inexact_sum(V h, V p, V q) noexcept {
        return L::template mismatch<false>({h - p, q}, {h - q, p});
    }

    static RADIX_KERNEL_INLINE unsigned evaluate(C x, C y, C& value) noexcept {
        if constexpr (std::same_as<T, Complex<float>>) {
            if constexpr (division) {
                const auto inv = V(1.) / L::fma(y.real, y.real, y.imag * y.imag);
                value = {L::fma(x.real, y.real, x.imag * y.imag) * inv,
                         L::residual(x.real, y.imag, x.imag * y.real) * inv};
            } else {
                value = {L::residual(x.imag, y.imag, x.real * y.real),
                         L::fma(x.real, y.imag, x.imag * y.real)};
            }
            // For a quotient include the sum and reciprocal errors.
            // For a product recheck any ambiguous sum before narrowing.
            constexpr auto guard = division ? 32 : 0;
            unsigned re = L::template narrow<guard>(value.real), im = L::template narrow<guard>(value.imag);
            if constexpr (!division) {
                if (!(re | im)) return 0;
                re &= inexact_sum(value.real, x.real * y.real, L::negate(x.imag) * y.imag);
                im &= inexact_sum(value.imag, x.real * y.imag, x.imag * y.real);
            }
            return re | im;
        } else {
            if (L::all_zero(y.imag)) return axis(x, y, value);
            if (L::all_zero(y.real)) {
                const C rotated = division ? C{x.imag, L::negate(x.real)} : C{L::negate(x.imag), x.real};
                return axis(rotated, C{y.imag, L::negate(y.real)}, value);
            }
            if constexpr (division) {
                const auto den = numeric::two_products<L>(y.real, y.real, y.imag, y.imag);
                const auto inv = V(1.) / den.hi;
                const auto a = numeric::two_products<L>(x.real, y.real, x.imag, y.imag);
                const auto b = numeric::two_products<L>(x.imag, y.real, x.real, L::negate(y.imag));
                const auto re = numeric::quotient_bounds<L>(a, den, inv);
                const auto im = numeric::quotient_bounds<L>(b, den, inv);
                value = {re.hi, im.hi};
                return L::outside(x, y) | L::template mismatch<true>(re, im);
            } else {
                const auto a = numeric::two_products<L>(x.real, y.real, L::negate(x.imag), y.imag);
                const auto b = numeric::two_products<L>(x.real, y.imag, x.imag, y.real);
                const auto re = product(a), im = product(b);
                value = {re.hi, im.hi};
                if (!L::template mismatch<false>(re, im)) return 0;
                const auto r = tighten(x.real, y.real, L::negate(x.imag), y.imag, a.hi, re);
                const auto i = tighten(x.real, y.imag, x.imag, y.real, b.hi, im);
                value = {r.hi, i.hi};
                return L::template mismatch<false>(r, i);
            }
        }
    }

    // When nearly parallel vectors cancel, the error estimate based
    // on the product scale is too pessimistic. In the cancellation
    // range p+q is exact by Sterbenz, and so are both FMA tails.
    // Keep their sum in two words and normalize it before division.
    static RADIX_KERNEL_INLINE numeric::TwoProducts<V> accurate(V a, V b, V c, V d) noexcept {
        const auto p = a * b, q = c * d;
        const auto s = p + q, z = s - p;
        const auto e = numeric::sum(L::error(a, b, s - z), L::error(c, d, z));
        const auto u = numeric::sum(s, e.hi);
        const auto v = numeric::sum(u.hi, u.lo + e.lo);
        return {v.hi, v.lo, L::abs(v.hi)};
    }

    RADIX_COLD static unsigned refine(C x, C y, C& value) noexcept {
        const auto outside = L::outside(x, y);
        if constexpr (division) {
            const auto den = numeric::two_products<L>(y.real, y.real, y.imag, y.imag);
            const auto inv = V(1.) / den.hi;
            const auto a = accurate(x.real, y.real, x.imag, y.imag);
            const auto b = accurate(x.imag, y.real, x.real, L::negate(y.imag));
            const auto re = numeric::quotient_bounds<L>(a, den, inv);
            const auto im = numeric::quotient_bounds<L>(b, den, inv);
            value = {re.hi + V(0.), im.hi + V(0.)};
            return outside | L::template mismatch<false>(re, im);
        } else {
            const auto a = accurate(x.real, y.real, L::negate(x.imag), y.imag);
            const auto b = accurate(x.real, y.imag, x.imag, y.real);
            const auto ra = a.scale * V(0x1p-99), rb = b.scale * V(0x1p-99);
            const numeric::Split<V> re{a.hi + (a.lo - ra), a.hi + (a.lo + ra)},
                im{b.hi + (b.lo - rb), b.hi + (b.lo + rb)};
            value = {re.hi + V(0.), im.hi + V(0.)};
            return outside | L::template mismatch<false>(re, im);
        }
    }

    RADIX_COLD static void retry(VectorView<T> x, VectorView<T> y, T* out, std::size_t i, C values,
                                 unsigned mask) noexcept {
        if constexpr (std::same_as<T, Complex<double>>) {
            if ((mask & (mask - 1)) != 0) {
                mask = refine(C::read(x, i), C::read(y, i), values);
                if (!mask) {
                    values.store(out + i);
                    return;
                }
            }
        }
        repair(x, y, out, i, values, mask);
    }

    RADIX_COLD static void repair(VectorView<T> x, VectorView<T> y, T* out, std::size_t i, C values,
                                  unsigned mask) noexcept {
        std::array<T, width> tmp;
        values.store(tmp.data());
        do {
            const auto k = C::template first<T>(mask);
            const auto j = i + k;
            const auto a = x[x.size() == 1 ? 0 : j], b = y[y.size() == 1 ? 0 : j];
            if constexpr (division)
                tmp[k] = radix::detail::portable_divide(a, b);
            else
                tmp[k] = radix::detail::portable_multiply(a, b);
            mask &= mask - 1;
        } while (mask);
        std::copy_n(tmp.data(), width, out + i);
    }

    template <bool Broadcast>
    static std::size_t packets(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t first,
                               std::size_t count) noexcept {
        const auto read = [](VectorView<T> x, std::size_t i) {
            if constexpr (Broadcast)
                return C::read(x, i);
            else
                return C::load(x.data() + i);
        };
        auto i = first;
        for (; i + width <= first + count; i += width) {
            C value;
            const auto mask = evaluate(read(x, i), read(y, i), value);
            if (mask)
                retry(x, y, out.data(), i, value, mask);
            else
                value.store(out.data() + i);
        }
        return i;
    }

    // Each finite, nonzero component pair divided by itself is 1 + 0i.
    // The invalid mask retains the scalar contract for zero, NaN and infinity.
    static std::size_t identity(VectorView<T> x, std::span<T> out, std::size_t first,
                                std::size_t count) noexcept {
        auto i = first;
        for (; i + width <= first + count; i += width) {
            const C z = C::load(x.data() + i);
            const auto bad = L::invalid_axis(z.real, z.imag, V(1.)) |
                             (L::mask(L::zeros(z.real)) & L::mask(L::zeros(z.imag)));
            const C one{V(1.), V(0.)};
            if (bad)
                repair(x, x, out.data(), i, one, bad);
            else
                one.store(out.data() + i);
        }
        return i;
    }

    static std::size_t run(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t first,
                           std::size_t count) noexcept {
        if constexpr (division) {
            if (x.data() == y.data() && x.size() == y.size()) return identity(x, out, first, count);
        }
        if (x.size() == y.size()) return packets<false>(x, y, out, first, count);
        return packets<true>(x, y, out, first, count);
    }
};
} // namespace radix::arithmetic::detail
