#include "tridiagonal.hpp"
#include "exact_factor.hpp"
#include "core/numeric/exact.hpp"
#include "refinement.hpp"
#include "core/backend/compensated.hpp"
#include "core/backend/simd/features.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace radix::linalg::detail {
bool strong_tridiagonal(MatrixView<double> a) noexcept {
    const auto n = a.rows();
    if (n < 4 || n > (1u << 20)) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(a(i, i));
        if (!(d >= 0x1p-380 && d <= 0x1p380)) return false;
        for (std::size_t j = 0; j < n; ++j) {
            const auto v = std::abs(a(i, j));
            if (!v || i == j) continue;
            if (i + 1 != j && j + 1 != i) return false;
            if (v > d * .25 || v < d * 0x1p-128) return false;
        }
    }
    return true;
}

// Each preceding pivot has magnitude at least 11/12 of its original
// diagonal. When no pivot can change, only one multiplier and one
// diagonal element need updating per row.
bool factor_tridiagonal(Matrix<double>& m) noexcept {
    const auto n = m.rows();
    for (std::size_t i = 1; i < n; ++i)
        if (std::abs(m(i, i - 1)) > .5 * std::abs(m(i - 1, i - 1))) return false;
    for (std::size_t i = 1; i < n; ++i) {
        m(i, i - 1) /= m(i - 1, i - 1);
        m(i, i) = std::fma(-m(i, i - 1), m(i - 1, i), m(i, i));
    }
    return true;
}

namespace {
using Pair = numeric::Split<double>;
using backend::math::multiply;
Pair add(Pair x, Pair y) noexcept {
    const auto sum = numeric::sum(x.hi, y.hi);
    return numeric::sum(sum.hi, sum.lo + (x.lo + y.lo));
}

Pair reciprocal(Pair x) noexcept {
    return backend::math::quotient<backend::math::Portable>(Pair{1., 0.}, x);
}

using Row = TridiagonalRow;

// With the diagonal in [1,2) in magnitude, both elimination
// multipliers have magnitude <= 1/3. Their recurrence contracts
// perturbations, including those introduced in earlier rows.
std::vector<Row> factors(MatrixView<double> a) {
    const auto n = a.rows();
    std::vector<Row> rows(n);
    Pair prior{};
    for (std::size_t i = 0; i < n; ++i) {
        auto& r = rows[i];
        r.shift = -std::ilogb(std::abs(a(i, i)));
        const auto scale = r.scale = std::scalbn(1., r.shift);
        const auto lower = i ? a(i, i - 1) * scale : 0., upper = i + 1 < n ? a(i, i + 1) * scale : 0.;
        const Pair diagonal{a(i, i) * scale, 0.};
        r.inverse = reciprocal(add(diagonal, multiply(Pair{lower, 0.}, prior)));
        r.forward = multiply(Pair{-lower, 0.}, r.inverse);
        prior = r.left = multiply(Pair{-upper, 0.}, r.inverse);
    }
    prior = {};
    for (auto i = n; i-- > 0;) {
        auto& r = rows[i];
        const auto lower = i ? a(i, i - 1) * r.scale : 0., upper = i + 1 < n ? a(i, i + 1) * r.scale : 0.;
        const auto pivot = add(Pair{a(i, i) * r.scale, 0.}, multiply(Pair{upper, 0.}, prior));
        r.center = reciprocal(add(pivot, multiply(Pair{lower, 0.}, i ? rows[i - 1].left : Pair{})));
        prior = r.right = multiply(Pair{-lower, 0.}, reciprocal(pivot));
    }
    return rows;
}

struct Value {
    Pair parts;
    int exponent;

    void propagate(Pair factor) noexcept {
        parts = multiply(parts, factor);
        if (parts.hi && std::abs(parts.hi) < 0x1p-256) {
            parts.hi *= 0x1p512;
            parts.lo *= 0x1p512;
            exponent = std::max(-2048, exponent - 512);
        }
    }

    bool read(double& z) const noexcept {
        if (!parts.hi) {
            z = 0.;
            return true;
        }
        const auto [hi, lo] = parts;
        z = std::scalbn(hi, exponent);
        if (!std::isfinite(z)) return false;
        if (std::abs(z) > 0x1p-1022) return refinement::midpoint_gap(hi, lo) > 0x1p-76 * std::abs(hi);
        // Round on the subnormal grid using both words.
        const auto v = std::abs(std::scalbn(hi, exponent + 1074));
        if (v < .25) {
            z = std::copysign(0., hi);
            return true;
        }
        const auto whole = std::floor(v);
        const auto gap = (v - whole - .5) + std::scalbn(hi < 0 ? -lo : lo, exponent + 1074);
        if (!(std::abs(gap) > v * 0x1p-76)) return false;
        z = std::copysign((whole + double(gap > 0)) * 0x1p-1074, hi);
        return true;
    }
};

// For a single source the solution is a product on each side of
// that row. Keep a separate exponent through long runs of tiny values.
template <class Retry>
bool column(const std::vector<Row>& rows, Matrix<double>& x, std::size_t j, std::size_t source, double b,
            const Retry& retry) {
    int e;
    const auto m = std::frexp(b, &e);
    const auto& r = rows[source];
    Value center{multiply(r.center, Pair{m, 0.}), e + r.shift};
    if (!center.read(x(source, j)) && !retry(source, j)) return false;
    auto v = center;
    for (auto i = source; i-- > 0;) {
        v.propagate(rows[i].left);
        if (!v.read(x(i, j)) && !retry(i, j)) return false;
    }
    v = center;
    for (auto i = source + 1; i < rows.size(); ++i) {
        v.propagate(rows[i].right);
        if (!v.read(x(i, j)) && !retry(i, j)) return false;
    }
    return true;
}

// Several exact zeros can be cheaper to verify as a whole column
// than as separate integer continuants. This also covers A x = A[:,j].
bool exact_column(MatrixView<double> a, MatrixView<double> b, const Matrix<double>& x, std::size_t j) {
    const auto n = a.rows();
    for (std::size_t i = 0; i < n; ++i) {
        numeric::ExactSum<double> residual;
        residual.product(b(i, j), 1.);
        if (i) residual.product(-a(i, i - 1), x(i - 1, j));
        residual.product(-a(i, i), x(i, j));
        if (i + 1 < n) residual.product(-a(i, i + 1), x(i + 1, j));
        if (residual.finite_sign()) return false;
    }
    return true;
}

template <class Retry>
bool solve(const std::vector<Row>& rows, MatrixView<double> a, MatrixView<double> b, Matrix<double>& x,
           std::size_t j, std::vector<Pair>& work, const Retry& retry) {
    const auto n = rows.size();
    std::size_t source = n;
    double peak = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& r = rows[i];
        const auto v = b(i, j) * r.scale;
        if (b(i, j)) {
            if (std::abs(v) < 0x1p-400 || std::abs(v) > 0x1p400) return false;
            source = source == n ? i : n + 1;
            peak = std::max(peak, std::abs(v));
        }
        work[i] = {v, 0.};
    }
    if (source < n) return column(rows, x, j, source, b(source, j), retry);
    if (source == n) {
        for (std::size_t i = 0; i < n; ++i) x(i, j) = 0;
        return true;
    }
    Pair prior{};
    for (std::size_t i = 0; i < n; ++i) {
        const auto& r = rows[i];
        prior = work[i] = add(multiply(work[i], r.inverse), multiply(r.forward, prior));
    }
    prior = {};
    const auto error = peak * 0x1p-86;
    std::size_t uncertain = 0;
    for (auto i = n; i-- > 0;) {
        prior = add(work[i], multiply(rows[i].left, prior));
        const auto gap = refinement::midpoint_gap(prior.hi, prior.lo);
        x(i, j) = std::abs(prior.hi) <= error ? 0. : prior.hi;
        work[i].lo = gap;
        uncertain += !(gap > error);
    }
    if (!uncertain || (uncertain > 1 && exact_column(a, b, x, j))) return true;
    for (std::size_t i = 0; i < n; ++i)
        if (!(work[i].lo > error) && !retry(i, j)) return false;
    return true;
}
} // namespace

std::optional<Matrix<double>> solve_tridiagonal(MatrixView<double> a, std::optional<MatrixView<double>> rhs) {
    const auto n = a.rows(), cols = rhs ? rhs->cols() : n;
    const auto rows = factors(a);
    std::vector<Pair> work(n);
    auto x = MatrixAccess::output<double>(n, cols);
    const auto retry = [&](std::size_t i, std::size_t j) {
        x(i, j) = exact_tridiagonal_entry(a, rhs, i, j);
        return std::isfinite(x(i, j));
    };
    if (!rhs) {
        for (std::size_t j = 0; j < n; ++j)
            if (!column(rows, x, j, j, 1., retry)) return {};
        return x;
    }
    SweepFn sweep = nullptr;
    std::size_t width = 1;
#ifdef RADIX_HAS_AVX512
    if (cols >= 8 && backend::use_avx512()) {
        sweep = sweep512;
        width = 8;
    }
#endif
#ifdef RADIX_HAS_FMA
    if (!sweep && cols >= 4 && backend::use_fma()) {
        sweep = sweep256;
        width = 4;
    }
#endif
    for (std::size_t j = 0; j < cols;) {
        const auto panel = std::min<std::size_t>(64, cols - j) / width * width;
        if (sweep && panel && sweep(rows, *rhs, x, j, panel)) {
            j += panel;
            continue;
        }
        const auto end = j + std::max<std::size_t>(panel, 1);
        for (; j < end; ++j)
            if (!solve(rows, a, *rhs, x, j, work, retry)) return {};
    }
    return x;
}
} // namespace radix::linalg::detail
