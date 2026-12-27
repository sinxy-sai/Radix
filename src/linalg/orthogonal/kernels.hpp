#pragma once

#include <radix/core/types.hpp>
#include <utility>

namespace radix::linalg::detail {

using Reflect = void (*)(double*, std::size_t, std::size_t, VectorView<double>, double);
using Inner = double (*)(const double*, const double*, std::size_t) noexcept;

struct Rotation {
    double c, tx, ty; // x' = c (x + tx y), y' = c (y + ty x)
};

using Squares = std::pair<double, double>;
using Rotate = Squares (*)(double*, double*, std::size_t, Rotation) noexcept;

struct Givens {
    double c, s;
};
using Sweep = void (*)(double*, std::size_t, std::span<const Givens>) noexcept;

// Lower triangular storage. Product writes w = A v. Update subtracts
// v w^T + w v^T from the same symmetric matrix.
using SymmetricProduct = void (*)(const double*, std::size_t, VectorView<double>, double*) noexcept;
using SymmetricUpdate = void (*)(double*, std::size_t, VectorView<double>, const double*) noexcept;

struct OrthogonalKernels {
    Reflect reflect, reflect_right;
    Sweep sweep;
    Inner inner;
    Rotate rotate, vectors;
    SymmetricProduct symmetric_product;
    SymmetricUpdate symmetric_update;
};

const OrthogonalKernels& orthogonal_kernels(std::size_t width) noexcept;
#ifdef RADIX_HAS_FMA
extern const OrthogonalKernels orthogonal256;
#endif
#ifdef RADIX_HAS_AVX512
extern const OrthogonalKernels orthogonal512;
#endif

} // namespace radix::linalg::detail
