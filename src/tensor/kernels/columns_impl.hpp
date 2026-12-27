#pragma once

#include "columns.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/numeric/shift_bound.hpp"
#include "linalg/reductions.hpp"

#ifdef RADIX_SIMD_512
#include "core/backend/simd/real512.hpp"
#else
#include "core/backend/simd/real256.hpp"
#endif

namespace radix::tensor::detail {
namespace {
using namespace backend::simd;

#ifdef RADIX_SIMD_512
using backend::avx512::RealLanes;
constexpr int chains = 8;
#else
using backend::avx2::RealLanes;
constexpr int chains = 4;
#endif

// Independent columns preserve the order of every rounded product. For
// min/max, keep a previous NaN and otherwise take the newer operand on
// ties (including opposite signs of zero), just like the scalar fold.
template <Reduction Op, Real T, std::size_t... I>
RADIX_KERNEL_INLINE void direct(const Columns<T>& tile, std::size_t offset, std::index_sequence<I...>) {
    using R = RealLanes<T>;
    constexpr auto step = sizeof(typename R::V) / sizeof(T);
    const auto* p = tile.data + offset;
    typename R::V acc[sizeof...(I)];
    if constexpr (Op == Reduction::product)
        ((acc[I] = R::splat(T{1})), ...);
    else
        ((acc[I] = R::load(p + I * step)), ...);
    const auto fold = [](auto a, auto b) {
        if constexpr (Op == Reduction::product) {
            return R::mul(a, b);
        } else {
            const auto m = Op == Reduction::minimum ? R::min(a, b) : R::max(a, b);
            return R::choose(R::template cmp<_CMP_UNORD_Q>(a, a), a, m);
        }
    };
    for (std::size_t i = Op == Reduction::product ? 0 : 1; i < tile.depth; ++i) {
        const auto* row = p + static_cast<std::ptrdiff_t>(i) * tile.stride;
        ((acc[I] = fold(acc[I], R::load(row + I * step))), ...);
    }
    (R::store(tile.out + offset + I * step, acc[I]), ...);
}

template <Reduction Op, Real T> std::size_t direct(const Columns<T>& tile) {
    constexpr auto step = sizeof(typename RealLanes<T>::V) / sizeof(T);
    std::size_t i = 0;
    for (; i + step * chains <= tile.width; i += step * chains)
        direct<Op>(tile, i, std::make_index_sequence<chains>{});
    for (; i + step <= tile.width; i += step) direct<Op>(tile, i, std::make_index_sequence<1>{});
    return i;
}

// The finite binary32 products are exact in binary64. Bound the error
// by Cauchy-Schwarz. For binary64 keep the high word on the same
// fixed grid as GEMM, accumulating only residuals into the low word.
// A failed range test or ambiguous endpoint replays one column.
template <Real T, bool Square> struct Chain {
    V high, low, squares;

    RADIX_KERNEL_INLINE void init(double bias) {
        high = splat(bias);
        low = squares = splat(0.);
    }
    RADIX_KERNEL_INLINE void add(const T* p) {
        const V x = unaligned(p);
        if constexpr (!Square) squares = madd(x, x, squares);
        if constexpr (std::same_as<T, float>) {
            if constexpr (Square)
                high = madd(x, x, high);
            else
                high = plus(high, x);
        } else {
            const auto next = Square ? madd(x, x, high) : plus(x, high);
            const auto delta = minus(high, next);
            low = plus(low, Square ? madd(x, x, delta) : plus(x, delta));
            high = next;
        }
    }
    void finish(const Columns<T>& tile, std::size_t offset, const numeric::ShiftBound& guard, bool mean) const {
        alignas(64) double h[lanes], l[lanes], m[lanes];
        write(h, minus(high, splat(guard.bias)));
        write(l, low);
        write(m, squares);
        const auto n = tile.depth;
        for (int j = 0; j < lanes; ++j) {
            T& dst = tile.out[offset + j];
            // Squares are monotone, so the last high word suffices
            // to check that every update stayed on the same grid.
            // For a signed sum, sum |x| <= sqrt(n * sum(x*x)).
            // The gate leaves more than n*16 of headroom in either
            // direction, covering all n <= 16384 roundings and gradual
            // underflow in the norm estimate.
            const bool valid =
                std::same_as<T, float> || (Square ? h[j] <= guard.bias * 0.25 : m[j] <= double(n) * 256.);
            if (valid) {
                using Acc = numeric::Accumulator<std::conditional_t<Square, double, T>>;
                const auto acc = [&] {
                    if constexpr (std::same_as<T, float>) {
                        const auto mass = Square ? h[j] : std::sqrt(double(n) * m[j]);
                        // n <= 16384. Two times n*u covers the error
                        // of the norm estimate as well as the sum itself.
                        return Acc::bounded(h[j], 0., mass * (double(n) * 0x1p-52));
                    } else
                        return Acc::bounded(h[j], l[j], guard.bound);
                }();
                const auto rounded = [&] {
                    if constexpr (Square)
                        return numeric::rounded_root<T>(acc, n);
                    else
                        return mean ? acc.certified_mean(n) : acc.certified(n);
                }();
                if (rounded) {
                    dst = *rounded;
                    continue;
                }
            }
            const auto* p = tile.data + offset + j;
            using linalg::detail::reduce_linear;
            if constexpr (Square)
                dst = reduce_linear<Reduction::norm>(p, tile.stride, n);
            else
                dst = mean ? reduce_linear<Reduction::mean>(p, tile.stride, n)
                           : reduce_linear<Reduction::sum>(p, tile.stride, n);
        }
    }
};

template <bool Square, Real T, std::size_t... I>
RADIX_KERNEL_INLINE void accurate(const Columns<T>& tile, std::size_t offset, const numeric::ShiftBound& guard, bool mean,
                                  std::index_sequence<I...>) {
    Chain<T, Square> acc[sizeof...(I)];
    (acc[I].init(guard.bias), ...);
    for (std::size_t i = 0; i < tile.depth; ++i) {
        const auto* row = tile.data + offset + static_cast<std::ptrdiff_t>(i) * tile.stride;
        (acc[I].add(row + I * lanes), ...);
    }
    (acc[I].finish(tile, offset + I * lanes, guard, mean), ...);
}

template <bool Square, Real T> std::size_t accurate(const Columns<T>& tile, bool mean) {
    if (tile.depth > 16384) return 0;
    numeric::ShiftBound guard{};
    if constexpr (std::same_as<T, double>) guard = numeric::ShiftBound::make(Square ? 256. : 16., tile.depth);
    std::size_t i = 0;
    for (; i + lanes * chains <= tile.width; i += lanes * chains)
        accurate<Square>(tile, i, guard, mean, std::make_index_sequence<chains>{});
    for (; i + lanes <= tile.width; i += lanes)
        accurate<Square>(tile, i, guard, mean, std::make_index_sequence<1>{});
    return i;
}
} // namespace

template <Real T> std::size_t RADIX_COLUMNS(Columns<T> tile, Reduction op) {
    switch (op) {
        case Reduction::sum:
        case Reduction::mean:
            return accurate<false>(tile, op == Reduction::mean);
        case Reduction::norm:
            return accurate<true>(tile, false);
        case Reduction::product:
            return direct<Reduction::product>(tile);
        case Reduction::minimum:
            return direct<Reduction::minimum>(tile);
        case Reduction::maximum:
            return direct<Reduction::maximum>(tile);
    }
    return 0;
}

template std::size_t RADIX_COLUMNS(Columns<float>, Reduction);
template std::size_t RADIX_COLUMNS(Columns<double>, Reduction);

} // namespace radix::tensor::detail
