#include "tridiagonal.hpp"
#include "core/numeric/exact.hpp"
#include <radix/linalg/factorization.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace radix::linalg::detail {
namespace {

// The tridiagonal reduction scales extreme components before iteration.
// A zero or subnormal squared length can still occur during deflation.
inline double radius(double x, double z) noexcept {
    const double q = x * x + z * z;
    if (q >= 0x1p-1022 && q < 0x1p1023) return std::sqrt(q);
    return std::hypot(x, z);
}

inline double tangent(double a, double b, double d) noexcept {
    double difference = a - d;
    if (std::abs(difference) < 0x1p-480 && std::abs(b) < 0x1p-480) {
        difference *= 0x1p600;
        b *= 0x1p600;
    }
    const auto half = difference * .5;
    return b / (half + std::copysign(radius(half, b), half));
}

bool split(double a, double b, double d) noexcept {
    constexpr auto u = std::numeric_limits<double>::epsilon() * .5;
    return std::abs(b) <= u * (std::abs(a) + std::abs(d));
}

} // namespace

void diagonalize_pair(double& a, double b, double& d, Givens& step) {
    if (!b) {
        step = {1., 0.};
        return;
    }
    // Work on the binade of the largest entry. Use the determinant of
    // the unscaled original entries for the smaller eigenvalue, even
    // when the larger one would overflow or the determinant underflows.
    const auto exponent = std::ilogb(std::max({std::abs(a), std::abs(b), std::abs(d)}));
    const auto x = std::scalbn(a, -exponent), y = std::scalbn(b, -exponent), z = std::scalbn(d, -exponent);
    const double t = y ? tangent(x, y, z) : 0.;
    const auto c = 1. / std::sqrt(1. + t * t);
    step = {c, t * c};
    const auto p = x + t * y, q = z - t * y;
    const bool first = std::abs(p) >= std::abs(q);
    const auto large = first ? p : q;
    numeric::ExactSum<double> det;
    det.product(a, d);
    det.product(-b, b);
    int scale{};
    const auto fraction = det.normalized(scale);
    const auto small = fraction == 0 ? 0. : std::scalbn(fraction / large, scale - exponent);
    const auto big = std::scalbn(large, exponent);
    a = first ? big : small;
    d = first ? small : big;
}

void diagonalize(std::span<double> d, std::span<double> e, Matrix<double>& rows,
                 const OrthogonalKernels& kernels) {
    const auto n = d.size();
    const bool vectors = rows.rows() != 0;
    std::vector<Givens> steps(vectors ? n - 1 : 0);
    auto right = n - 1;
    std::size_t remaining = 64 * n;
    while (right) {
        auto left = right;
        while (left && !split(d[left - 1], e[left - 1], d[left])) --left;
        if (left) e[left - 1] = 0.;
        if (left == right) {
            --right;
            continue;
        }
        if (left + 1 == right) {
            Givens pair;
            diagonalize_pair(d[left], e[left], d[right], pair);
            if (vectors) kernels.sweep(&rows(left, 0), n, {&pair, 1});
            right = left == 0 ? 0 : left - 1;
            continue;
        }
        if (!remaining--) throw LinAlgError("symmetric QR iteration did not converge");
        // Wilkinson shift, the eigenvalue of the trailing 2-by-2
        // minor nearest to its bottom right entry.
        const auto t = tangent(d[right - 1], e[right - 1], d[right]);
        double x = (d[left] - d[right]) + t * e[right - 1], z = e[left];
        for (std::size_t k = left; k < right; ++k) {
            // Normalize before division so a subnormal length cannot spoil the rotation.
            const bool tiny = std::abs(x) < 0x1p-480 && std::abs(z) < 0x1p-480;
            if (tiny) {
                x *= 0x1p600;
                z *= 0x1p600;
            }
            const double r = radius(x, z);
            const double c = r ? x / r : 1., s = r ? z / r : 0.;
            if (k != left) e[k - 1] = tiny ? r * 0x1p-600 : r;
            if (vectors) steps[k - left] = {c, s};
            const auto a = d[k], b = e[k], h = d[k + 1];
            const double cs = c * s;
            // Apply G T G^T. Use the nearer diagonal entry as the
            // starting point and preserve the trace of the pair.
            if (std::abs(c) >= std::abs(s)) {
                const auto change = s * (2 * c * b + s * (h - a));
                d[k] = a + change;
                d[k + 1] = h - change;
            } else {
                const auto change = c * (2 * s * b + c * (a - h));
                d[k] = h + change;
                d[k + 1] = a - change;
            }
            x = e[k] = (c - s) * (c + s) * b + cs * (h - a);
            if (k + 1 < right) {
                z = s * e[k + 1];
                e[k + 1] *= c;
            }
        }
        if (vectors) kernels.sweep(&rows(left, 0), n, {steps.data(), right - left});
    }
}

} // namespace radix::linalg::detail
