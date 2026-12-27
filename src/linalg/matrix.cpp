#include <radix/linalg.hpp>
#include <radix/core/backend.hpp>
#include "kernels/dispatch.hpp"
#include "gemm/operand.hpp"
#include "gemm/structured.hpp"
#include "complex.hpp"
#include "reductions.hpp"
#include "core/backend/simd/features.hpp"
#include "core/memory/matrix_access.hpp"
#include <radix/core/execution.hpp>

#include <algorithm>
#include <array>

namespace radix::linalg {

const char* gemm_backend() noexcept {
    if (backend::use_avx512()) return "avx512";
    return backend::use_fma() ? "avx2_fma" : "scalar";
}

namespace {

template <Real T>
void scalar_tile(MatrixView<T> a, MatrixView<T> b, std::span<T> result, std::size_t row, std::size_t col,
                 std::size_t rows, std::size_t cols) {
    for (std::size_t i = row; i < row + rows; ++i) {
        std::array<detail::Accumulator<T>, detail::cols_per_tile> sums{};
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const T aik = a(i, k);
            for (std::size_t j = 0; j < cols; ++j) sums[j].product(aik, b(k, col + j));
        }
        for (std::size_t j = 0; j < cols; ++j)
            result[i * b.cols() + col + j] =
                sums[j].finish(a.cols(), [&](std::size_t k) { return std::pair{a(i, k), b(k, col + j)}; });
    }
}

#ifdef RADIX_HAS_FMA
// The binary64 path shifts by a bound derived from max |x|. Widened
// binary32 dots use the square sum of x for Cauchy-Schwarz instead.
template <Real T> double vector_measure(VectorView<T> x) {
    if constexpr (std::same_as<T, double>)
        return detail::simd::maximum(x);
    else
        return detail::simd::norm256(x, 1.).approximate();
}
#endif

template <Real T> void matvec_kernel(MatrixView<T> a, VectorView<T> x, std::span<T> result) {
    if (result.empty()) return;
    if (!a.cols()) return std::fill(result.begin(), result.end(), T{});
#ifdef RADIX_HAS_FMA
    if (a.rows() >= 4 && a.cols() >= 8 && a.cols() <= 16384 && backend::use_fma()) {
        const auto measure = vector_measure(x);
        if (measure >= 0x1p-450 && measure <= 0x1p450) {
            auto kernel = detail::simd::gemv256<T>;
#ifdef RADIX_HAS_AVX512
            if (backend::use_avx512()) kernel = detail::simd::gemv512<T>;
#endif
            constexpr std::size_t batch = 16;
            const auto blocks = (a.rows() + batch - 1) / batch;
            const auto useful = a.rows() * a.cols() / 16384;
            if (useful < 2 || execution::thread_limit() == 1)
                return kernel(a, x, result.data(), 0, a.rows(), measure);
            execution::parallel_for(blocks, useful, [&](std::size_t task) {
                kernel(a, x, result.data(), task * batch, std::min(a.rows(), (task + 1) * batch), measure);
            });
            return;
        }
    }
#endif
    constexpr std::size_t block = 8;
    const auto tasks = (a.rows() + block - 1) / block;
    const auto grain = std::max<std::size_t>(1, 32768 / a.cols());
    execution::parallel_for(tasks, a.rows() / grain, [&](std::size_t task) {
        const auto last = std::min(a.rows(), (task + 1) * block);
        for (auto i = task * block; i < last; ++i) result[i] = dot(a.row(i), x);
    });
}

#ifdef RADIX_HAS_FMA
template <Real T> bool vecmat_fast(VectorView<T> x, MatrixView<T> b, std::span<T> result) {
    if (b.cols() < 8) return false;
    const auto measure = vector_measure(x);
    if (measure >= 0x1p-450 && measure <= 0x1p450) {
        auto kernel = detail::simd::transposed256<T>;
        auto capacity = detail::simd::strip_width;
#ifdef RADIX_HAS_AVX512
        if (backend::use_avx512()) {
            kernel = detail::simd::transposed512<T>;
            if (b.rows() >= 512) capacity = detail::simd::wide_strip;
        }
#endif
        const auto n = b.cols();
        const auto useful = b.rows() * n / 16384;
        const auto tasks = useful > 1 ? std::min(useful, execution::thread_limit()) : 1;
        const auto width = std::clamp<std::size_t>((n / tasks + 63) / 64 * 64, 64, capacity);
        const auto blocks = (n + width - 1) / width;
        execution::parallel_for(blocks, useful, [&](std::size_t block) {
            // A strip must contain at least one full AVX-512 vector.
            const auto first = std::min(block * width, n - 8);
            const auto last = block + 1 == blocks ? n : std::min((block + 1) * width, n - 8);
            kernel(b, x, result.data(), first, last, measure);
        });
        return true;
    }
    return false;
}
#endif

template <Real T> void matmul_kernel(MatrixView<T> a, MatrixView<T> b, std::span<T> result) {
    if (result.empty()) return;
    if (!a.cols()) return std::fill(result.begin(), result.end(), T{});
    if (b.cols() == 1 && b.row_stride() == 1) return matvec_kernel(a, b.storage(), result);
    // Reject dense rows/columns without allocating a selection map.
    if (detail::structured::candidate(a, b)) {
        namespace sp = detail::structured;
        auto product = sp::product<sp::Scalar<T>, T>;
#ifdef RADIX_HAS_FMA
        if (b.cols() >= 4 && backend::use_fma()) product = sp::product256<T>;
#endif
        if (product(a, b, result)) return;
    }
#ifdef RADIX_HAS_FMA
    if ((a.rows() <= 8 || b.cols() <= 8) && backend::use_fma() && detail::narrow<T>(a, b, result)) return;
    if (a.rows() >= 4 && b.cols() >= 4 && a.cols() >= 4 && backend::use_fma() &&
        detail::simd::gemm<T>(a, b, result))
        return;
#endif
    constexpr auto height = detail::rows_per_tile, width = detail::cols_per_tile;
    const auto row_tiles = (a.rows() + height - 1) / height;
    const auto col_tiles = (b.cols() + width - 1) / width;
    const auto grain = std::max<std::size_t>(1, 32768 / a.cols());
#ifdef RADIX_HAS_FMA
    const bool packed = a.cols() >= 8 && b.cols() >= 4 && backend::use_fma();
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
}

template <ComplexScalar T> void matmul_kernel(MatrixView<T> a, MatrixView<T> b, std::span<T> result) {
    detail::complex_product(a, b, result);
}

template <ComplexScalar T> void matvec_kernel(MatrixView<T> a, VectorView<T> x, std::span<T> result) {
    detail::complex_product(a, MatrixView<T>(x, x.size(), 1), result);
}

template <Scalar T>
void validate_output(VectorView<T> a, VectorView<T> b, std::span<T> out, std::size_t size) {
    if (out.size() != size) throw ShapeError("incorrect product output length");
    if (memory::overlaps(a, out) || memory::overlaps(b, out))
        throw ShapeError("matrix product output overlaps input");
}

} // namespace

#ifdef RADIX_HAS_FMA
// A handful of long dots can reuse the vector kernels directly. A transposed
// dense operand changes which kernel owns the output, without a matrix copy.
template <Real T> bool detail::narrow(const Operand<T>& a, const Operand<T>& b, std::span<T> result) {
    const auto m = a.rows(), k = a.cols(), n = b.cols();
    if (k < 8 || k > 16384 || std::min(m, n) > 8) return false;
    const auto row_limit = std::same_as<T, double> && backend::use_avx512() ? 8u : 4u;
    const auto col_limit = std::same_as<T, float> ? 6u : 8u;
    if (std::min(m, n) >= 4 && k < 32) return false;
    auto dense = [](const Operand<T>& x) {
        const auto size = (x.rows() - 1) * x.row_stride() + x.cols();
        return MatrixView<T>({x.origin, size}, x.rows(), x.cols(), x.row_stride());
    };
    auto apply = [&](const Operand<T>& mat, VectorView<T> x, std::span<T> y) {
        if (!mat.contiguous_rows()) return vecmat_fast(x, dense(mat.transpose()), y);
        matvec_kernel(dense(mat), x, y);
        return true;
    };
    memory::Workspace scratch;
    const auto bt = b.transpose();
    if (m <= row_limit && (bt.contiguous_rows() || (b.contiguous_rows() && n >= 8))) {
        for (std::size_t i = 0; i < m; ++i) {
            auto x = gather(a.at(i), a.col_step, k, scratch);
            if (!apply(bt, x, result.subspan(i * n, n))) return false;
        }
        return true;
    }
    if (n <= col_limit && m <= 32768 &&
        (a.contiguous_rows() || (a.transpose().contiguous_rows() && m >= 8))) {
        memory::Workspace temp;
        auto buf = n == 1 ? result : temp.get<T>(m);
        for (std::size_t j = 0; j < n; ++j) {
            auto x = gather(b.at(0, j), b.row_step, k, scratch);
            if (!apply(a, x, buf)) return false;
            if (n > 1)
                for (std::size_t i = 0; i < m; ++i) result[i * n + j] = buf[i];
        }
        return true;
    }
    return false;
}

template bool detail::narrow(const detail::Operand<float>&, const detail::Operand<float>&, std::span<float>);
template bool detail::narrow(const detail::Operand<double>&, const detail::Operand<double>&,
                             std::span<double>);
#endif

template <Scalar T> void matvec_into(MatrixView<T> a, VectorView<T> x, std::span<T> out) {
    if (a.cols() != x.size()) throw ShapeError("matvec requires a.cols == x.size");
    validate_output(a.storage(), x, out, a.rows());
    matvec_kernel(a, x, out);
}

template <Scalar T> void vecmat_into(VectorView<T> x, MatrixView<T> a, std::span<T> out) {
    if (x.size() != a.rows()) throw ShapeError("vecmat requires x.size == a.rows");
    validate_output(x, a.storage(), out, a.cols());
    matmul_kernel(MatrixView<T>(x, 1, x.size()), a, out);
}

template <Scalar T> void matmul_into(MatrixView<T> a, MatrixView<T> b, std::span<T> out) {
    if (a.cols() != b.rows()) throw ShapeError("matmul requires a.cols == b.rows");
    validate_output(a.storage(), b.storage(), out, memory::checked_product(a.rows(), b.cols()));
    matmul_kernel(a, b, out);
}

template <Scalar T> Buffer<T> matvec(MatrixView<T> a, VectorView<T> x) {
    if (a.cols() != x.size()) throw ShapeError("matvec requires a.cols == x.size");
    auto result = memory::detail::BufferAccess::output<T>(a.rows());
    matvec_kernel(a, x, result.span());
    return result;
}

template <Scalar T> Buffer<T> vecmat(VectorView<T> x, MatrixView<T> a) {
    if (x.size() != a.rows()) throw ShapeError("vecmat requires x.size == a.rows");
    auto result = memory::detail::BufferAccess::output<T>(a.cols());
    matmul_kernel(MatrixView<T>(x, 1, x.size()), a, result.span());
    return result;
}

template <Scalar T> Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b) {
    if (a.cols() != b.rows()) throw ShapeError("matmul requires a.cols == b.rows");
    auto result = memory::detail::MatrixAccess::output<T>(a.rows(), b.cols());
    matmul_kernel(a, b, result.span());
    return result;
}

#define RADIX_MATRICES(T)                                                                                    \
    template void matvec_into(MatrixView<T>, VectorView<T>, std::span<T>);                                   \
    template void vecmat_into(VectorView<T>, MatrixView<T>, std::span<T>);                                   \
    template void matmul_into(MatrixView<T>, MatrixView<T>, std::span<T>);                                   \
    template Buffer<T> matvec(MatrixView<T>, VectorView<T>);                                                 \
    template Buffer<T> vecmat(VectorView<T>, MatrixView<T>);                                                 \
    template Matrix<T> matmul(MatrixView<T>, MatrixView<T>)
RADIX_MATRICES(float);
RADIX_MATRICES(double);
RADIX_MATRICES(Complex<float>);
RADIX_MATRICES(Complex<double>);
#undef RADIX_MATRICES

} // namespace radix::linalg
