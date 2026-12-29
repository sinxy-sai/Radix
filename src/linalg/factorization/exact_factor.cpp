#include "exact_factor.hpp"
#include "linalg/structure.hpp"
#include "arithmetic/dyadic.hpp"
#include <radix/linalg/factorization.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace radix::linalg::detail {
namespace {
using arithmetic::BigInt;
using arithmetic::detail::as_uint;
using arithmetic::detail::Dyadic;
using arithmetic::detail::power_of_two;

// Exponent of the least significant set bit of a nonzero binary64 value.
int grid(double value) {
    const Dyadic d(std::abs(value));
    return d.exponent + std::countr_zero(d.mantissa);
}

BigInt integer(double value, int exponent) {
    if (!value) return {};
    const Dyadic d(std::abs(value));
    auto x = d.exponent >= exponent ? BigInt(d.mantissa) * power_of_two(d.exponent - exponent)
                                    : BigInt(d.mantissa >> (exponent - d.exponent));
    return value < 0 ? -x : x;
}

int quotient_exponent(const BigInt& a, const BigInt& b) {
    int k = static_cast<int>(a.bit_length()) - static_cast<int>(b.bit_length());
    if (k >= 0 ? a < b * power_of_two(k) : a * power_of_two(-k) < b) --k;
    return k;
}

// Round (x/y) * 2^e directly to the requested normal or subnormal grid.
// Both integers are exact. Picking the grid before division avoids double
// rounding of float results and ties near the underflow boundary.
template <Real T> T ratio(const BigInt& x, const BigInt& y, int e) {
    using Limits = std::numeric_limits<T>;
    if (x.is_zero()) return 0;
    const bool negative = x.negative() != y.negative();
    const auto a = x.negative() ? -x : x;
    const auto b = y.negative() ? -y : y;
    const auto top = quotient_exponent(a, b) + e;
    if (top >= Limits::max_exponent) return negative ? -Limits::infinity() : Limits::infinity();
    if (top < Limits::min_exponent - Limits::digits - 1) return negative ? -T{0} : T{0};
    const auto unit = std::max(top + 1, Limits::min_exponent) - Limits::digits;
    const auto numerator = e > unit ? a * power_of_two(e - unit) : a;
    const auto denominator = e < unit ? b * power_of_two(unit - e) : b;
    auto [whole, rem] = numerator.divmod(denominator);
    auto q = as_uint(whole);
    const auto twice = rem + rem;
    if (twice > denominator || (twice == denominator && (q & 1))) ++q;
    const auto magnitude = std::scalbn(static_cast<T>(q), unit);
    return negative ? -magnitude : magnitude;
}

// Round sqrt(2^e * a/b). The hardware root supplies only an initial
// candidate. Compare the squared midpoints on the integer grid, including
// when the exact square would underflow as a binary64 number.
template <Real T> T root(const BigInt& a, const BigInt& b, int e) {
    if (a.is_zero()) return 0;
    using Limits = std::numeric_limits<T>;
    const int top = quotient_exponent(a, b) + e;
    const int binade = top >= 0 ? top / 2 : (top - 1) / 2;
    const int unit = std::max(binade + 1, Limits::min_exponent) - Limits::digits;
    if (binade < unit - 1) return 0;
    auto q = static_cast<std::uint64_t>(std::sqrt(ratio<double>(a, b, e - 2 * unit)));
    const int shift = e - 2 * unit + 2;
    const auto numerator = shift > 0 ? a * power_of_two(shift) : a;
    const auto denominator = shift < 0 ? b * power_of_two(-shift) : b;
    auto square = [&](std::uint64_t t) { return BigInt(t) * t * denominator; };
    for (;;) {
        const auto upper = square(2 * q + 1);
        if (numerator > upper || ((q & 1) && numerator == upper)) {
            ++q;
            continue;
        }
        if (q) {
            const auto lower = square(2 * q - 1);
            if (numerator < lower || ((q & 1) && numerator == lower)) {
                --q;
                continue;
            }
        }
        return std::scalbn(static_cast<T>(q), unit);
    }
}

template <Real T> bool encode(MatrixView<T> a, Buffer<int>& scale, std::vector<BigInt>& values) {
    const auto n = a.rows();
    for (std::size_t i = 0; i < n; ++i) {
        int exponent = 1024;
        for (auto v : a.row(i))
            if (v) exponent = std::min(exponent, grid(v));
        if (exponent == 1024) return false;
        scale[i] = exponent;
        for (std::size_t j = 0; j < n; ++j) values[i * n + j] = integer(a(i, j), exponent);
    }
    return true;
}
} // namespace

// Integer continuants for the two chains on either side of row i.
// Each row is scaled independently, including the corresponding RHS.
// The boundary and RHS numerators share the chain determinant.
double exact_tridiagonal_entry(MatrixView<double> a, std::optional<MatrixView<double>> rhs, std::size_t i,
                               std::size_t j) {
    struct Chain {
        BigInt determinant = 1, edge, value;
    };
    const auto n = a.rows();
    const auto inputs = [&](std::size_t k) {
        const double lo = k ? a(k, k - 1) : 0., hi = k + 1 < n ? a(k, k + 1) : 0.;
        const double b = rhs ? (*rhs)(k, j) : double(k == j);
        auto exponent = grid(a(k, k));
        for (const double v : {lo, hi, b})
            if (v) exponent = std::min(exponent, grid(v));
        struct Row {
            BigInt lo, hi, diag, b;
        };
        return Row{integer(lo, exponent), integer(hi, exponent), integer(a(k, k), exponent),
                   integer(b, exponent)};
    };
    const auto advance = [&](Chain& chain, std::size_t k, bool forward) {
        const auto row = inputs(k);
        const auto& in = forward ? row.lo : row.hi;
        const auto& out = forward ? row.hi : row.lo;
        auto pivot = row.diag * chain.determinant - in * chain.edge;
        chain.value = row.b * chain.determinant - in * chain.value;
        chain.edge = out * chain.determinant;
        chain.determinant = std::move(pivot);
    };
    Chain left, right;
    for (std::size_t k = 0; k < i; ++k) advance(left, k, true);
    for (auto k = n; k-- > i + 1;) advance(right, k, false);
    const auto row = inputs(i);
    auto combine = [&](const BigInt& v, const BigInt& x, const BigInt& y) {
        return (v * left.determinant - row.lo * x) * right.determinant - row.hi * y * left.determinant;
    };
    const auto numerator = combine(row.b, left.value, right.value);
    const auto denominator = combine(row.diag, left.edge, right.edge);
    return ratio<double>(numerator, denominator, 0);
}

// A midpoint in the final determinant calls for a sign decision in
// integer arithmetic. Bareiss elimination only needs the trailing
// block. The preceding pivot divides each of these minors exactly.
double exact_determinant(MatrixView<double> a) {
    const auto n = a.rows();
    if (!n) return 1.;
    Buffer<int> scale(n);
    std::vector<BigInt> m(n * n);
    if (!encode(a, scale, m)) return 0.;
    int power = 0, sign = 1;
    for (int shift : scale.span()) power += shift;
    BigInt last = 1;
    for (std::size_t k = 0; k + 1 < n; ++k) {
        auto pivot = k;
        while (pivot < n && m[pivot * n + k].is_zero()) ++pivot;
        if (pivot == n) return 0.;
        if (pivot != k) {
            for (auto j = k; j < n; ++j) std::swap(m[k * n + j], m[pivot * n + j]);
            sign = -sign;
        }
        const auto& d = m[k * n + k];
        for (auto i = k + 1; i < n; ++i) {
            const auto& multiplier = m[i * n + k];
            for (auto j = k + 1; j < n; ++j) {
                auto& cell = m[i * n + j];
                auto value = d * cell - multiplier * m[k * n + j];
                cell = k ? value / last : std::move(value);
            }
        }
        last = d;
    }
    return sign * ratio<double>(m.back(), 1, power);
}

ExactFactor::ExactFactor(MatrixView<double> a) : scale_(a.rows()), numerators_(a.rows() * a.rows()) {
    const auto n = a.rows();
    std::vector<BigInt> values(n * n);
    if (!encode(a, scale_, values)) return;
    int sign = 1;
    for (std::size_t i = 0; i < n; ++i) {
        power_ += scale_[i];
        numerators_[i * n + i] = 1;
    }

    // Fraction-free Gauss-Jordan on [B | I], B = diag(2^-scale) A.
    // Each division by the preceding pivot is exact. On exit the left
    // block is d I and the right block is d inv(B), including pivot signs.
    BigInt previous = 1;
    for (std::size_t k = 0; k < n; ++k) {
        auto pivot = k;
        while (pivot < n && values[pivot * n + k].is_zero()) ++pivot;
        if (pivot == n) return;
        if (pivot != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(values[pivot * n + j], values[k * n + j]);
                std::swap(numerators_[pivot * n + j], numerators_[k * n + j]);
            }
            sign = -sign;
        }
        const auto& diagonal = values[k * n + k];
        for (std::size_t i = 0; i < n; ++i) {
            if (i == k) continue;
            const auto& f = values[i * n + k];
            auto eliminate = [&](std::vector<BigInt>& m, std::size_t j) {
                auto value = diagonal * m[i * n + j] - f * m[k * n + j];
                m[i * n + j] = k ? value / previous : std::move(value);
            };
            for (auto j = k + 1; j < n; ++j) eliminate(values, j);
            for (std::size_t j = 0; j < n; ++j) eliminate(numerators_, j);
        }
        previous = diagonal;
    }
    denominator_ = std::move(previous);
    finish(sign);
}

void ExactFactor::finish(int sign) {
    determinant = sign * ratio<double>(denominator_, 1, power_);
    const auto bits = static_cast<int>(denominator_.bit_length());
    const double m = std::abs(ratio<double>(denominator_, 1, 1 - bits));
    logarithm = {denominator_.negative() ? -sign : sign,
                 std::fma(static_cast<double>(power_ + bits - 1), 0x1.62e42fefa39efp-1, std::log(m))};
}

std::shared_ptr<ExactFactor> ExactFactor::attempt(MatrixView<double> a) {
    if (a.rows() <= limit) return std::make_shared<ExactFactor>(a);
    auto components = small_components(a, limit);
    if (components.empty()) return {};
    auto result = std::make_shared<ExactFactor>();
    result->denominator_ = 1;
    int sign = 1;
    for (auto& group : components) {
        const auto block = principal_block(a, group);
        auto factor = std::make_unique<ExactFactor>(block.view());
        if (!factor->logarithm.first) return result;
        // Multiply before converting to binary64. Opposite block scales
        // can cancel even if both block determinants are out of range.
        const auto& d = factor->denominator_;
        result->denominator_ = result->denominator_ * (d.negative() ? -d : d);
        result->power_ += factor->power_;
        sign *= factor->logarithm.first;
        result->blocks_.push_back({std::move(group), std::move(factor)});
    }
    result->finish(sign);
    return result;
}

template <Real T> Matrix<T> ExactFactor::solve(MatrixView<double> rhs) const {
    const auto n = rhs.rows();
    Matrix<T> x(n, rhs.cols());
    if (!rhs.cols()) return x;
    if (!blocks_.empty()) {
        for (const auto& [indices, factor] : blocks_) {
            Matrix<double> b(indices.size(), rhs.cols());
            for (std::size_t i = 0; i < indices.size(); ++i)
                std::copy_n(rhs.row(indices[i]).data(), rhs.cols(), b.data() + i * rhs.cols());
            const auto y = factor->solve<T>(b.view());
            for (std::size_t i = 0; i < indices.size(); ++i)
                std::copy_n(y.data() + i * rhs.cols(), rhs.cols(), x.data() + indices[i] * rhs.cols());
        }
        return x;
    }
    std::vector<BigInt> b(n);
    for (std::size_t j = 0; j < rhs.cols(); ++j) {
        int exponent = 4096;
        for (std::size_t i = 0; i < n; ++i)
            if (rhs(i, j)) exponent = std::min(exponent, grid(rhs(i, j)) - scale_[i]);
        if (exponent == 4096) continue;
        for (std::size_t i = 0; i < n; ++i) b[i] = integer(rhs(i, j), scale_[i] + exponent);
        for (std::size_t i = 0; i < n; ++i) {
            BigInt value;
            for (std::size_t k = 0; k < n; ++k)
                if (!b[k].is_zero()) value = value + numerators_[i * n + k] * b[k];
            x(i, j) = ratio<T>(value, denominator_, exponent);
        }
    }
    return x;
}

// On a positive definite matrix the unpivoted Bareiss pivots are
// positive leading principal minors. Test their exact signs and recover
// L_ik from a ratio of minors, with a single rounding for each entry.
template <Real T> Matrix<T> exact_cholesky(MatrixView<T> a) {
    const auto n = a.rows();
    Buffer<int> scale(n);
    std::vector<BigInt> values(n * n);
    if (!encode(a, scale, values)) throw LinAlgError("matrix is not positive definite");
    BigInt previous = 1;
    Matrix<T> result(n, n);
    for (std::size_t k = 0; k < n; ++k) {
        const auto& pivot = values[k * n + k];
        if (pivot.negative() || pivot.is_zero()) throw LinAlgError("matrix is not positive definite");
        result(k, k) = root<T>(pivot, previous, scale[k]);
        const auto denominator = pivot * previous;
        for (auto i = k + 1; i < n; ++i) {
            const auto& v = values[i * n + k];
            const auto magnitude = root<T>(v * v, denominator, 2 * scale[i] - scale[k]);
            result(i, k) = v.negative() ? -magnitude : magnitude;
            for (auto j = k + 1; j < n; ++j) {
                auto x = values[i * n + j] * pivot - v * values[k * n + j];
                values[i * n + j] = k ? x / previous : std::move(x);
            }
        }
        previous = pivot;
    }
    return result;
}

template Matrix<float> exact_cholesky(MatrixView<float>);
template Matrix<double> exact_cholesky(MatrixView<double>);
template Matrix<float> ExactFactor::solve<float>(MatrixView<double>) const;
template Matrix<double> ExactFactor::solve<double>(MatrixView<double>) const;

} // namespace radix::linalg::detail
