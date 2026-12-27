#include "householder.hpp"

#include <radix/linalg/products.hpp>

namespace radix::linalg {
namespace detail {

// Produce H = I - tau v v^T, H x = beta e_1. Choose beta with the
// opposite sign to x[0], so x[0]-beta never loses leading bits.
double make_reflector(std::span<double> x, double& beta) {
    double peak = 0;
    for (std::size_t i = 1; i < x.size(); ++i) peak = std::max(peak, std::abs(x[i]));
    if (!peak) {
        beta = x[0];
        return 0;
    }
    peak = std::max(peak, std::abs(x[0]));
    const int shift = peak < 0x1p-480 ? -std::ilogb(peak) : 0;
    if (shift)
        for (auto& t : x) t = std::scalbn(t, shift);
    const auto r = -std::copysign(linalg::norm<double>(x), x[0]);
    const auto lead = x[0] - r;
    const double tau = -lead / r;
    x[0] = 1;
    for (std::size_t i = 1; i < x.size(); ++i) x[i] /= lead;
    beta = shift ? std::scalbn(r, -shift) : r;
    return tau;
}

Householder::Householder(Matrix<double> a)
    : packed(std::move(a)), tau(std::min(packed.rows(), packed.cols())), scale(packed.cols()),
      reflect(orthogonal_kernels(packed.cols()).reflect) {
    const auto m = packed.rows(), n = packed.cols();
    if (!tau.size()) return;
    Buffer<double> work(m);
    Buffer<double> peak(n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) peak[j] = std::max(peak[j], std::abs(packed(i, j)));
    for (std::size_t j = 0; j < n; ++j) {
        if (!peak[j] || (peak[j] >= 0x1p-450 && peak[j] <= 0x1p450)) continue;
        scale[j] = std::ilogb(peak[j]);
        for (std::size_t i = 0; i < m; ++i) packed(i, j) = std::scalbn(packed(i, j), -scale[j]);
    }
    for (std::size_t j = 0; j < tau.size(); ++j) {
        auto v = work.span().first(m - j);
        for (std::size_t i = j; i < m; ++i) v[i - j] = packed(i, j);
        tau[j] = make_reflector(v, packed(j, j));
        if (!tau[j]) continue;
        for (std::size_t i = j + 1; i < m; ++i) packed(i, j) = v[i - j];
        if (j + 1 < n) reflect(&packed(j, j + 1), n - j - 1, n, v, tau[j]);
    }
}

Matrix<double> Householder::upper() const {
    Matrix<double> r(tau.size(), packed.cols());
    for (std::size_t j = 0; j < packed.cols(); ++j)
        for (std::size_t i = 0; i < std::min(j + 1, tau.size()); ++i)
            r(i, j) = scale[j] ? std::scalbn(packed(i, j), scale[j]) : packed(i, j);
    return r;
}

void Householder::apply(Matrix<double>& x, Action action) const {
    if (!x.cols()) return;
    Buffer<double> work(x.rows());
    for (std::size_t k = 0; k < tau.size(); ++k) {
        const auto j = action == Action::transpose ? k : tau.size() - 1 - k;
        if (!tau[j]) continue;
        auto v = work.span().first(x.rows() - j);
        v[0] = 1;
        for (std::size_t i = j + 1; i < x.rows(); ++i) v[i - j] = packed(i, j);
        const auto start = action == Action::basis ? j : 0;
        reflect(&x(j, start), x.cols() - start, x.cols(), v, tau[j]);
    }
}

Matrix<double> Householder::basis() const {
    Matrix<double> q(packed.rows(), tau.size());
    for (std::size_t i = 0; i < tau.size(); ++i) q(i, i) = 1;
    apply(q, Action::basis);
    return q;
}

} // namespace detail

template <Real T> QRResult<T> qr(MatrixView<T> a) {
    const detail::Householder factor(detail::copy_finite(a));
    return {detail::cast_result<T>(factor.basis()), detail::cast_result<T>(factor.upper())};
}
template QRResult<float> qr(MatrixView<float>);
template QRResult<double> qr(MatrixView<double>);

} // namespace radix::linalg
