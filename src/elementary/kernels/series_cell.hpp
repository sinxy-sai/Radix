#pragma once

#include "core/backend/compensated.hpp"

namespace radix::backend::tables {

// Eight coefficients in the two operand orders of the first Estrin FMA.
// Keep the generated sources in increasing power order so the independent
// coefficient and tail checks need no knowledge of the in-memory layout.
struct alignas(32) SeriesTail {
    double even[4], odd[4];

    constexpr SeriesTail() noexcept : even{}, odd{} {}
    constexpr SeriesTail(double a, double b, double c, double d,
                         double e, double f, double g, double h) noexcept
        : even{a, e, c, g}, odd{b, f, d, h} {}

    constexpr double operator[](unsigned i) const noexcept {
        return (i & 1 ? odd : even)[(i & 2) + (i >> 2)];
    }
};

// Taylor expansion about a dyadic center. The constant and linear
// coefficients retain a second word for the rounding test.
// The most common lookups touch exactly two cache lines. Put the
// constant, slope and displacement on the first line, and the two
// aligned vector operands of the polynomial on the second.
struct SeriesCell {
    double center, guard;
    math::Split<double> value, slope;
    double padding[2]{};
    SeriesTail tail;

    constexpr SeriesCell(double x, math::Split<double> v, math::Split<double> d, SeriesTail p,
                         double radius = 0.) noexcept
        : center(x), guard(radius), value(v), slope(d), tail(p) {}
};

// The trigonometric reduction computes its own displacement. Store
// the cell-specific error budget in place of the center.
struct TangentCell {
    double guard;
    math::Split<double> value, slope;
    double padding[3]{};
    SeriesTail tail;

    constexpr TangentCell(double limit, math::Split<double> v, math::Split<double> d, SeriesTail p) noexcept
        : guard(limit), value(v), slope(d), tail(p) {}
};

static_assert(sizeof(SeriesCell) == 128 && sizeof(TangentCell) == 128);

} // namespace radix::backend::tables
