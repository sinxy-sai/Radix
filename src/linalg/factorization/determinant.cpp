#include "determinant.hpp"
#include "exact_factor.hpp"
#include "kernels/paired.hpp"
#include "core/backend/simd/features.hpp"
#include "core/numeric/accumulator.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace radix::linalg {
namespace {
using Pair = numeric::Split<double>;

inline Pair multiply(Pair a, Pair b) {
    const double p = a.hi * b.hi;
    const double e = std::fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
    return numeric::fast_sum(p, e);
}

// Preserve the error of each product and each subtraction. The two
// words only need normalizing when their row or column becomes a pivot.
void subtract_row(double* hi, double* lo, const double* u, const double* tail, Pair q, std::size_t count) {
    for (std::size_t j = 0; j < count; ++j) {
        const auto p = q.hi * u[j];
        const auto e = std::fma(q.hi, u[j], -p) + (q.hi * tail[j] + q.lo * u[j]);
        const auto d = numeric::sum(hi[j], -p);
        hi[j] = d.hi;
        lo[j] += d.lo - e;
    }
}
detail::PairedFn step_kernel() {
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) return detail::paired512;
#endif
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return detail::paired256;
#endif
    return [](detail::PairedBlock b) noexcept { detail::paired_update(b, subtract_row); };
}

void add_exponent(numeric::Accumulator<double>& logs, std::int64_t e) {
    logs.product(static_cast<double>(e), 0x1.62e42fefa39efp-1);
    logs.product(static_cast<double>(e), 0x1.abc9e3b39803fp-56);
}
} // namespace

const std::optional<LUFactor::Balanced::Product>& LUFactor::Balanced::get(const LUFactor& f) {
    std::call_once(once, [&] { product = evaluate(f); });
    return product;
}

std::optional<LUFactor::Balanced::Product> LUFactor::Balanced::evaluate(const LUFactor& f) {
    const auto n = f.size();
    const auto pitch = (n + 14) / 8 * 8;
    Matrix<double> hi(n, pitch), lo(n, pitch);
    const auto update = step_kernel();
    Product result{{static_cast<double>(f.parity_), 0.}, 0, {}};
    for (std::size_t i = 0; i < n; ++i) {
        const auto row = f.permutation_[i];
        const auto shift = f.shifts_[row];
        const double scale = std::scalbn(1., shift);
        for (std::size_t j = 0; j < n; ++j) hi(i, j) = f.original_(row, j) * scale;
        result.exponent -= shift;
    }
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t j = k; j < n; ++j) {
            const auto v = numeric::sum(hi(k, j), lo(k, j));
            hi(k, j) = v.hi;
            lo(k, j) = v.lo;
        }
        const auto diagonal = hi(k, k);
        if (!std::isfinite(diagonal) || !diagonal) return {};
        int e, adjust;
        const auto m = std::frexp(diagonal, &e);
        const auto p = multiply(result.mantissa, {m, std::scalbn(lo(k, k), -e)});
        result.mantissa.hi = std::frexp(p.hi, &adjust);
        result.mantissa.lo = std::scalbn(p.lo, -adjust);
        result.exponent += e + adjust;
        update({&hi(k, k), &lo(k, k), n - k, pitch});
    }
    if (result.near_midpoint()) result.exact = detail::exact_determinant(f.original_.view());
    return result;
}

bool LUFactor::Balanced::Product::near_midpoint() const noexcept {
    if (exponent < -1074 || exponent > 1024) return false;
    // The leading word is in [1/2,1). Measure the distance in these
    // coordinates, also when the output grid becomes coarser.
    const auto m = std::abs(mantissa.hi);
    const auto t = mantissa.hi < 0 ? -mantissa.lo : mantissa.lo;
    if (exponent >= -1021) {
        const auto half = (m == .5 && t < 0 && exponent > -1021) ? 0x1p-55 : 0x1p-54;
        return std::abs(t) >= half - 0x1p-83;
    }
    const int bits = static_cast<int>(exponent) + 1074;
    const auto v = std::scalbn(m, bits);
    const auto gap = (v - std::floor(v) - .5) + std::scalbn(t, bits);
    return std::abs(gap) <= std::scalbn(0x1p-83, bits);
}

double LUFactor::Balanced::Product::value() const noexcept {
    if (exact) return *exact;
    // Crossing the subnormal boundary must round the two words together.
    if (exponent < -1074) return std::copysign(0., mantissa.hi);
    if (exponent >= -1021)
        return std::scalbn(mantissa.hi, static_cast<int>(std::min<std::int64_t>(exponent, 1025)));
    const auto scale = std::scalbn(1., static_cast<int>(exponent));
    numeric::ExactSum<double> sum;
    sum.product(mantissa.hi, scale);
    sum.product(mantissa.lo, scale);
    return std::copysign(sum.rounded(), mantissa.hi);
}

std::pair<int, double> LUFactor::Balanced::Product::logarithm() const noexcept {
    auto m = std::abs(mantissa.hi);
    auto e = exponent;
    if (m < 0x1.6a09e667f3bcdp-1) {
        m *= 2;
        --e;
    }
    numeric::Accumulator<double> logs;
    logs.add(std::log(m));
    logs.add(mantissa.lo / mantissa.hi);
    add_exponent(logs, e);
    return {mantissa.hi < 0 ? -1 : 1, logs.approximate()};
}

double LUFactor::det() const {
    if (!size()) return 1;
    if (exact_) return exact_->determinant;
    if (singular()) return 0;
    if (size() == 2)
        return numeric::rounded_pair(original_(0, 0), original_(1, 1), -original_(0, 1), original_(1, 0));
    if (balanced_) {
        if (const auto& high = balanced_->get(*this)) return high->value();
    }
    double m = parity_;
    std::int64_t e = 0;
    for (std::size_t i = 0; i < size(); ++i) {
        int exp, carry;
        m = std::frexp(m * std::frexp(packed_(i, i), &exp), &carry);
        e += exp + carry - shifts_[i];
    }
    return std::scalbn(m, static_cast<int>(std::clamp<std::int64_t>(e, -4096, 4096)));
}

std::pair<int, double> LUFactor::slogdet() const {
    if (!size()) return {1, 0};
    if (exact_) return exact_->logarithm;
    if (singular()) return {0, -std::numeric_limits<double>::infinity()};
    if (balanced_) {
        if (const auto& high = balanced_->get(*this)) return high->logarithm();
    }
    int sign = parity_;
    std::int64_t e = 0;
    numeric::Accumulator<double> logs;
    for (std::size_t i = 0; i < size(); ++i) {
        const auto x = packed_(i, i);
        if (x < 0) sign = -sign;
        int exp;
        double m = std::frexp(std::abs(x), &exp);
        if (m < 0x1.6a09e667f3bcdp-1) {
            m *= 2;
            --exp;
        }
        e += exp - shifts_[i];
        logs.add(std::log(m));
    }
    // Sum the binary exponents as integers before taking logarithms.
    add_exponent(logs, e);
    return {sign, logs.approximate()};
}

} // namespace radix::linalg
