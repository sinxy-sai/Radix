#include <radix/linalg.hpp>
#include <radix/core/backend.hpp>
#include "kernels/dispatch.hpp"
#include "backend/simd/features.hpp"
#include "core/memory/buffer_access.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <array>

namespace radix::memory::detail {

// Every nonempty product kernel overwrites the complete result, including
// partial tiles. Keep the public zero-initializing constructor unchanged.
struct MatrixAccess {
    template<Real T>
    static Matrix<T> output(std::size_t rows, std::size_t cols) {
        return Matrix<T>(BufferAccess::output<T>(checked_product(rows, cols)), rows, cols);
    }
};

}  // namespace radix::memory::detail

namespace radix::linalg {

const char* gemm_backend() noexcept {
    if (backend::avx512_enabled()) return "avx512";
    return backend::fma_enabled() ? "avx2_fma" : "scalar";
}

namespace {

template<Real T>
void scalar_tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result, std::size_t row,
                 std::size_t col, std::size_t rows, std::size_t cols) {
    for (std::size_t i = row; i < row + rows; ++i) {
        std::array<detail::Accumulator<T>, detail::cols_per_tile> sums{};
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const T aik = a(i, k);
            for (std::size_t j = 0; j < cols; ++j)
                sums[j].product(aik, b(k, col + j));
        }
        for (std::size_t j = 0; j < cols; ++j)
            result(i, col + j) = sums[j].finish(a.cols(), [&](std::size_t k) {
                return std::pair{a(i, k), b(k, col + j)};
            });
    }
}

}  // namespace

template<Real T>
Buffer<T> matvec(MatrixView<T> a, VectorView<T> x) {
    if (a.cols() != x.size()) throw ShapeError("matvec requires a.cols == x.size");
    if (!a.cols()) return Buffer<T>(a.rows());
    auto result = memory::detail::BufferAccess::output<T>(a.rows());
#ifdef RADIX_HAS_FMA
    if (a.rows() >= 4 && a.cols() >= 32 && a.cols() <= 8192 && backend::fma_enabled()) {
        double peak = 1.;
        if constexpr (std::same_as<T, double>) peak = detail::simd::maximum(x);
        if (peak >= 0x1p-450 && peak <= 0x1p450) {
            auto kernel = detail::simd::gemv256<T>;
#ifdef RADIX_HAS_AVX512
            if (backend::avx512_enabled()) kernel = detail::simd::gemv512<T>;
#endif
            constexpr std::size_t batch = 16;
            const auto blocks = (a.rows() + batch - 1) / batch;
            const auto useful = a.rows() * a.cols() / (std::same_as<T, float> ? 131072 : 65536);
            execution::parallel_for(blocks, useful, [&](std::size_t task) {
                kernel(a, x, result.data(), task * batch, std::min(a.rows(), (task + 1) * batch), peak);
            });
            return result;
        }
    }
#endif
    constexpr std::size_t block = 8;
    const auto tasks = (a.rows() + block - 1) / block;
    const auto grain = std::max<std::size_t>(1, 32768 / a.cols());
    execution::parallel_for(tasks, a.rows() / grain, [&](std::size_t task) {
        const auto last = std::min(a.rows(), (task + 1) * block);
        for (auto i = task * block; i < last; ++i)
            result[i] = dot(a.row(i), x);
    });
    return result;
}

template<Real T>
Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b) {
    if (a.cols() != b.rows()) throw ShapeError("matmul requires a.cols == b.rows");
    if (!a.rows() || !b.cols() || !a.cols()) return Matrix<T>(a.rows(), b.cols());
    auto result = memory::detail::MatrixAccess::output<T>(a.rows(), b.cols());
#ifdef RADIX_HAS_FMA
    if (a.rows() >= 4 && b.cols() >= 4 && a.cols() >= 4 && backend::fma_enabled() &&
        detail::simd::gemm(a, b, result)) return result;
#endif
    constexpr auto height = detail::rows_per_tile, width = detail::cols_per_tile;
    const auto row_tiles = (a.rows() + height - 1) / height;
    const auto col_tiles = (b.cols() + width - 1) / width;
    const auto grain = std::max<std::size_t>(1, 32768 / a.cols());
#ifdef RADIX_HAS_FMA
    const bool packed = a.cols() >= 8 && b.cols() >= 4 && backend::fma_enabled();
#endif
    // Each tile owns all k contributions to its output cells. Scheduling
    // never changes the sum order or requires an atomic matrix update.
    execution::parallel_for(row_tiles * col_tiles, a.rows() * b.cols() / grain, [&](std::size_t t) {
        const auto row = (t / col_tiles) * height, col = (t % col_tiles) * width;
        const auto rows = std::min(height, a.rows() - row);
        const auto cols = std::min(width, b.cols() - col);
#ifdef RADIX_HAS_FMA
        if (packed && detail::simd::tile(a, b, result, row, col, rows, cols)) return;
#endif
        scalar_tile(a, b, result, row, col, rows, cols);
    });
    return result;
}

template Buffer<float> matvec(MatrixView<float>, VectorView<float>);
template Buffer<double> matvec(MatrixView<double>, VectorView<double>);
template Matrix<float> matmul(MatrixView<float>, MatrixView<float>);
template Matrix<double> matmul(MatrixView<double>, MatrixView<double>);

}  // namespace radix::linalg
