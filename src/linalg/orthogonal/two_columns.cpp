#include "spectrum.hpp"

#include <radix/linalg/products.hpp>
#include "core/numeric/accumulator.hpp"

namespace radix::linalg::detail {
namespace {

// The dominant direction only needs absolute accuracy. Form its angle
// from the diagonal difference and twice the off-diagonal entry. Never
// obtain the small singular value by subtracting the two eigenvalues.
struct Direction {
    double c, s;

    Direction(double delta, double cross) {
        if (cross == 0) {
            c = delta >= 0;
            s = delta < 0;
            return;
        }
        const double q = std::abs(delta) + std::hypot(delta, cross);
        const double t = cross / q;
        c = 1. / std::sqrt(1. + t * t);
        s = t * c;
        if (delta < 0) std::swap(c, s);
    }
};

Singular minor_value(double a, double b, double c, double d) noexcept {
    numeric::ExactSum<double> sum;
    sum.product(a, d);
    sum.product(-b, c);
    int exponent;
    const auto value = sum.normalized(exponent);
    return {value, exponent};
}

// A tall matrix has m-1 minors with the pivot row. Scale all of them
// together after cancellation. Ordinary products far from overflow and
// underflow use Kahan's difference of products, including the error of b*c.
int minors(VectorView<double> x, VectorView<double> y, std::size_t pivot, std::span<double> z,
           bool ordinary) {
    const auto a = x[pivot], b = y[pivot];
    if (ordinary) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            const auto p = b * x[i];
            z[i] = std::fma(a, y[i], -p) + std::fma(-b, x[i], p);
        }
        return 0;
    }
    Buffer<int> power(x.size());
    int common = -4096;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto v = minor_value(a, b, x[i], y[i]);
        z[i] = v.value;
        power[i] = v.exponent;
        if (v.value) common = std::max(common, v.exponent);
    }
    if (common == -4096) return 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (z[i]) z[i] = std::scalbn(z[i], power[i] - common);
    return common;
}

} // namespace

Spectrum two_columns(MatrixView<double> columns, bool vectors) {
    const auto m = columns.cols();
    const auto x = columns.row(0), y = columns.row(1);
    Spectrum result{Matrix<double>(vectors ? m : 0, vectors ? 2 : 0),
                    Matrix<double>(vectors ? 2 : 0, vectors ? 2 : 0), std::vector<Singular>(2)};
    double peak = 0;
    bool ordinary = true;
    for (auto row : {x, y}) {
        for (const auto z : row) {
            peak = std::max(peak, std::abs(z));
            ordinary &= !z || std::abs(z) >= 0x1p-400;
        }
    }
    if (!peak) {
        if (vectors) result.vt(0, 0) = result.vt(1, 1) = result.u(0, 0) = result.u(1, 1) = 1.;
        return result;
    }
    const int exponent = peak > 0x1p200 || peak < 0x1p-200 ? std::ilogb(peak) : 0;
    const auto scale = [=](double z) { return exponent ? std::scalbn(z, -exponent) : z; };
    double delta = 0, cross = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const auto a = scale(x[i]), b = scale(y[i]);
        delta += (a - b) * (a + b);
        cross += a * b;
    }
    const Direction v(delta, 2 * cross);
    if (vectors) {
        result.vt(0, 0) = result.vt(1, 1) = v.c;
        result.vt(0, 1) = v.s;
        result.vt(1, 0) = -v.s;
    }
    const auto project = [&](std::size_t i) { return v.c * scale(x[i]) + v.s * scale(y[i]); };
    auto& large = result.singular[0];
    auto& small = result.singular[1];
    if (m == 2) {
        const double u = project(0), w = project(1);
        const double h = std::sqrt(u * u + w * w);
        large = {h, exponent};
        const auto det = minor_value(x[0], y[0], x[1], y[1]);
        small = {std::abs(det.value) / h, det.exponent - exponent};
        if (vectors) {
            const double sign = std::copysign(1., det.value);
            result.u(0, 0) = u / h;
            result.u(1, 0) = w / h;
            result.u(0, 1) = -sign * result.u(1, 0);
            result.u(1, 1) = sign * result.u(0, 0);
        }
        return result;
    }

    Buffer<double> u(m), z(m);
    std::size_t pivot = 0;
    for (std::size_t i = 0; i < m; ++i) {
        u[i] = project(i);
        if (std::abs(u[i]) > std::abs(u[pivot])) pivot = i;
    }
    const double anchor = u[pivot];
    large = {linalg::norm<double>(u.span()), exponent};
    for (std::size_t i = 0; i < m; ++i) {
        u[i] /= large.value;
        if (vectors) result.u(i, 0) = u[i];
    }
    // If w = A v and q = A (-s,c), then z_i = w_p q_i - q_p w_i.
    // Projecting z orthogonal to w therefore gives w_p times the other
    // column, even if evaluating A (-s,c) directly would lose every bit.
    // Since z_p = 0 and |w_p| is maximal, the projection shortens z by
    // a factor of at most sqrt(m). Reorthogonalize to suppress roundoff.
    const auto shift = minors(x, y, pivot, z.span(), ordinary && !exponent);
    for (int pass = 0; pass < 2; ++pass) {
        const auto dot = linalg::dot<double>(u.span(), z.span());
        for (std::size_t i = 0; i < m; ++i) z[i] -= dot * u[i];
    }
    const double h = linalg::norm<double>(z.span());
    if (h) {
        small = {h / std::abs(anchor), shift - exponent};
        if (vectors) {
            const double sign = std::copysign(1., anchor);
            for (std::size_t i = 0; i < m; ++i) result.u(i, 1) = sign * (z[i] / h);
        }
    }
    return result;
}

} // namespace radix::linalg::detail
