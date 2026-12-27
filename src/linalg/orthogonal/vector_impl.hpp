#pragma once

#include "kernels.hpp"
#include "core/backend/simd/fp64.hpp"
#include <cmath>

namespace radix::linalg::detail {
namespace {

using namespace backend::simd;

template <unsigned N>
RADIX_KERNEL_INLINE void reflect_panel(double* a, std::size_t stride, VectorView<double> v, double tau) {
    V dots[N], other[N];
    for (unsigned k = 0; k < N; ++k) {
        dots[k] = unaligned(a + k * lanes);
        other[k] = splat(0.);
    }
    std::size_t i = 1;
    for (; i + 1 < v.size(); i += 2) {
        const auto s = splat(v[i]), t = splat(v[i + 1]);
        for (unsigned k = 0; k < N; ++k) {
            dots[k] = madd(s, unaligned(a + i * stride + k * lanes), dots[k]);
            other[k] = madd(t, unaligned(a + (i + 1) * stride + k * lanes), other[k]);
        }
    }
    for (unsigned k = 0; k < N; ++k) {
        if (i < v.size()) dots[k] = madd(splat(v[i]), unaligned(a + i * stride + k * lanes), dots[k]);
        dots[k] = times(splat(tau), plus(dots[k], other[k]));
    }
    for (i = 0; i < v.size(); ++i) {
        const auto s = splat(v[i]);
        for (unsigned k = 0; k < N; ++k) {
            auto* row = a + i * stride + k * lanes;
            write_unaligned(row, minus_product(s, dots[k], unaligned(row)));
        }
    }
}

void reflect_vector(double* a, std::size_t width, std::size_t stride, VectorView<double> v, double tau) {
    std::size_t j = 0;
    for (; j + 4 * lanes <= width; j += 4 * lanes) reflect_panel<4>(a + j, stride, v, tau);
    for (; j + lanes <= width; j += lanes) reflect_panel<1>(a + j, stride, v, tau);
    if (j == width) return;
#ifdef RADIX_SIMD_512
    const auto mask = static_cast<__mmask8>((1u << (width - j)) - 1);
    const auto load = [mask](const double* p) { return _mm512_maskz_loadu_pd(mask, p); };
    const auto store = [mask](double* p, V y) { _mm512_mask_storeu_pd(p, mask, y); };
#else
    const auto mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(width - j)),
                                         _mm256_set_epi64x(3, 2, 1, 0));
    const auto load = [mask](const double* p) { return _mm256_maskload_pd(p, mask); };
    const auto store = [mask](double* p, V y) { _mm256_maskstore_pd(p, mask, y); };
#endif
    V x = load(a + j), y = splat(0.);
    std::size_t i = 1;
    for (; i + 1 < v.size(); i += 2) {
        x = madd(splat(v[i]), load(a + i * stride + j), x);
        y = madd(splat(v[i + 1]), load(a + (i + 1) * stride + j), y);
    }
    if (i < v.size()) x = madd(splat(v[i]), load(a + i * stride + j), x);
    const auto t = times(splat(tau), plus(x, y));
    for (i = 0; i < v.size(); ++i) {
        auto* p = a + i * stride + j;
        store(p, minus_product(splat(v[i]), t, load(p)));
    }
}

double inner_vector(const double* a, const double* b, std::size_t n) noexcept {
    V x[4]{};
    std::size_t i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes)
        for (int j = 0; j < 4; ++j)
            x[j] = madd(unaligned(a + i + j * lanes), unaligned(b + i + j * lanes), x[j]);
    for (; i + lanes <= n; i += lanes) x[0] = madd(unaligned(a + i), unaligned(b + i), x[0]);
    double total = horizontal(plus(plus(x[0], x[1]), plus(x[2], x[3])));
    for (; i < n; ++i) total = std::fma(a[i], b[i], total);
    return total;
}

template <bool Norms> Squares rotate_vector(double* a, double* b, std::size_t n, Rotation r) noexcept {
    V ax = splat(0.), by = splat(0.);
    const auto c = splat(r.c), tx = splat(r.tx), ty = splat(r.ty);
    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto x = unaligned(a + i), y = unaligned(b + i);
        const auto u = times(c, madd(tx, y, x)), v = times(c, madd(ty, x, y));
        if constexpr (Norms) {
            ax = madd(u, u, ax);
            by = madd(v, v, by);
        }
        write_unaligned(a + i, u);
        write_unaligned(b + i, v);
    }
    double x = 0, y = 0;
    if constexpr (Norms) {
        x = horizontal(ax);
        y = horizontal(by);
    }
    for (; i < n; ++i) {
        const auto u = std::fma(r.tx, b[i], a[i]) * r.c;
        const auto v = std::fma(r.ty, a[i], b[i]) * r.c;
        if constexpr (Norms) {
            x = std::fma(u, u, x);
            y = std::fma(v, v, y);
        }
        a[i] = u;
        b[i] = v;
    }
    return {x, y};
}

void reflect_right(double* a, std::size_t rows, std::size_t stride, VectorView<double> v, double tau) {
    for (std::size_t i = 0; i < rows; ++i) {
        auto* row = a + i * stride;
        const auto t = tau * inner_vector(row, v.data(), v.size());
        const auto k = splat(t);
        std::size_t j = 0;
        for (; j + lanes <= v.size(); j += lanes)
            write_unaligned(row + j, minus_product(k, unaligned(v.data() + j), unaligned(row + j)));
        for (; j < v.size(); ++j) row[j] = std::fma(-t, v[j], row[j]);
    }
}

void symmetric_product(const double* a, std::size_t stride, VectorView<double> v, double* w) noexcept {
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto* row = a + i * stride;
        const V vi = splat(v[i]);
        auto left = splat(0.), right = splat(0.);
        std::size_t j = 0;
        for (; j + 2 * lanes <= i; j += 2 * lanes) {
            const auto x = unaligned(row + j), y = unaligned(row + j + lanes);
            left = madd(x, unaligned(v.data() + j), left);
            right = madd(y, unaligned(v.data() + j + lanes), right);
            write_unaligned(w + j, madd(x, vi, unaligned(w + j)));
            write_unaligned(w + j + lanes, madd(y, vi, unaligned(w + j + lanes)));
        }
        if (j + lanes <= i) {
            const auto x = unaligned(row + j);
            left = madd(x, unaligned(v.data() + j), left);
            write_unaligned(w + j, madd(x, vi, unaligned(w + j)));
            j += lanes;
        }
        double t = std::fma(row[i], v[i], horizontal(plus(left, right)));
        for (; j < i; ++j) {
            w[j] = std::fma(row[j], v[i], w[j]);
            t = std::fma(row[j], v[j], t);
        }
        w[i] = t;
    }
}

void symmetric_update(double* a, std::size_t stride, VectorView<double> v, const double* w) noexcept {
    for (std::size_t i = 0; i < v.size(); ++i) {
        auto* row = a + i * stride;
        const auto u = splat(v[i]), z = splat(w[i]);
        std::size_t j = 0;
        for (; j + lanes <= i + 1; j += lanes) {
            const auto t = minus_product(u, unaligned(w + j), unaligned(row + j));
            write_unaligned(row + j, minus_product(z, unaligned(v.data() + j), t));
        }
        for (; j <= i; ++j) row[j] = std::fma(-w[i], v[j], std::fma(-v[i], w[j], row[j]));
    }
}

// Apply adjacent Givens rotations to contiguous singular vectors. Reuse
// the second output of a step as the first input of the next one.
template <unsigned N>
RADIX_KERNEL_INLINE void rotate_tile(double* a, std::size_t n, std::span<const Givens> steps) {
    V row[N];
    for (unsigned k = 0; k < N; ++k) row[k] = unaligned(a + k * lanes);
    for (const auto [c, s] : steps) {
        const auto co = splat(c), si = splat(s);
        for (unsigned k = 0; k < N; ++k) {
            const auto next = unaligned(a + n + k * lanes);
            const auto value = madd(si, next, times(co, row[k]));
            row[k] = minus_product(si, row[k], times(co, next));
            write_unaligned(a + k * lanes, value);
        }
        a += n;
    }
    for (unsigned k = 0; k < N; ++k) write_unaligned(a + k * lanes, row[k]);
}

void sweep(double* a, std::size_t n, std::span<const Givens> steps) noexcept {
    std::size_t j = 0;
    for (; j + 4 * lanes <= n; j += 4 * lanes) rotate_tile<4>(a + j, n, steps);
    for (; j + lanes <= n; j += lanes) rotate_tile<1>(a + j, n, steps);
    for (; j < n; ++j) {
        auto* p = a + j;
        auto x = *p;
        for (auto [c, s] : steps) {
            const auto y = p[n];
            *p = std::fma(s, y, c * x);
            x = std::fma(-s, x, c * y);
            p += n;
        }
        *p = x;
    }
}

} // namespace

#ifdef RADIX_SIMD_512
constinit const OrthogonalKernels orthogonal512
#else
constinit const OrthogonalKernels orthogonal256
#endif
    {reflect_vector,       reflect_right,     sweep,           inner_vector, rotate_vector<true>,
     rotate_vector<false>, symmetric_product, symmetric_update};

} // namespace radix::linalg::detail
