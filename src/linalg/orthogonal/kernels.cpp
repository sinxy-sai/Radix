#include "kernels.hpp"
#include "core/backend/simd/features.hpp"

namespace radix::linalg::detail {
namespace {

void reflect_scalar(double* a, std::size_t width, std::size_t stride, VectorView<double> v, double tau) {
    for (std::size_t j = 0; j < width; ++j) {
        double dot = a[j];
        for (std::size_t i = 1; i < v.size(); ++i) dot += v[i] * a[i * stride + j];
        const double t = tau * dot;
        a[j] -= t;
        for (std::size_t i = 1; i < v.size(); ++i) a[i * stride + j] -= v[i] * t;
    }
}

double inner_scalar(const double* a, const double* b, std::size_t n) noexcept {
    double x = 0, y = 0, z = 0, w = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        x += a[i] * b[i];
        y += a[i + 1] * b[i + 1];
        z += a[i + 2] * b[i + 2];
        w += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) x += a[i] * b[i];
    return (x + y) + (z + w);
}

template <bool Norms> Squares rotate_scalar(double* a, double* b, std::size_t n, Rotation r) noexcept {
    double x = 0, y = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = (a[i] + r.tx * b[i]) * r.c;
        const double v = (b[i] + r.ty * a[i]) * r.c;
        if constexpr (Norms) {
            x += u * u;
            y += v * v;
        }
        a[i] = u;
        b[i] = v;
    }
    return {x, y};
}

void reflect_right_scalar(double* a, std::size_t rows, std::size_t stride, VectorView<double> v, double tau) {
    for (std::size_t i = 0; i < rows; ++i) {
        auto* row = a + i * stride;
        const auto t = tau * inner_scalar(row, v.data(), v.size());
        for (std::size_t j = 0; j < v.size(); ++j) row[j] -= v[j] * t;
    }
}

void sweep_scalar(double* a, std::size_t n, std::span<const Givens> steps) noexcept {
    for (auto [c, s] : steps) {
        for (std::size_t j = 0; j < n; ++j) {
            const double x = a[j], y = a[n + j];
            a[j] = c * x + s * y;
            a[n + j] = c * y - s * x;
        }
        a += n;
    }
}

void symmetric_product(const double* a, std::size_t stride, VectorView<double> v, double* w) noexcept {
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto* row = a + i * stride;
        double t = row[i] * v[i];
        for (std::size_t j = 0; j < i; ++j) {
            w[j] += row[j] * v[i];
            t += row[j] * v[j];
        }
        w[i] = t;
    }
}

void symmetric_update(double* a, std::size_t stride, VectorView<double> v, const double* w) noexcept {
    for (std::size_t i = 0; i < v.size(); ++i) {
        auto* row = a + i * stride;
        for (std::size_t j = 0; j <= i; ++j) row[j] = (row[j] - v[i] * w[j]) - w[i] * v[j];
    }
}

constexpr OrthogonalKernels portable{reflect_scalar,    reflect_right_scalar, sweep_scalar,
                                     inner_scalar,      rotate_scalar<true>,  rotate_scalar<false>,
                                     symmetric_product, symmetric_update};
} // namespace

const OrthogonalKernels& orthogonal_kernels(std::size_t width) noexcept {
#ifdef RADIX_HAS_AVX512
    if (width >= 16 && backend::use_avx512()) return orthogonal512;
#endif
#ifdef RADIX_HAS_FMA
    if (width >= 4 && backend::use_fma()) return orthogonal256;
#endif
    (void)width;
    return portable;
}

} // namespace radix::linalg::detail
