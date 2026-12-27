#include "linalg/kernels/lanes256.hpp"

namespace radix::linalg::detail::simd {
namespace {

constexpr std::size_t depth = 128;
constexpr std::size_t groups = cols_per_tile / 4;
using Panel = __m256d[groups][depth];
template <Real T> using MatrixLanes = std::conditional_t<std::same_as<T, float>, FloatProducts, Lanes>;

// Pack a panel of B in the order used by the register kernel. Padding is
// local to the panel, never read past a user row or written past its end.
template <Real T>
bool pack(MatrixView<T> b, std::size_t k, std::size_t col, std::size_t n, std::size_t width,
          Panel& panel) noexcept {
    auto unsafe = _mm256_setzero_pd();
    for (std::size_t t = 0; t < n; ++t) {
        const T* row = b.row(k + t).data() + col;
        for (std::size_t j = 0; j < width; j += 4) {
            __m256d v;
            if (j + 4 <= width)
                v = load(row + j);
            else {
                alignas(32) double tail[4]{};
                for (std::size_t l = 0; l < width - j; ++l) tail[l] = row[j + l];
                v = _mm256_load_pd(tail);
            }
            if constexpr (std::same_as<T, double>) {
                const auto small = _mm256_cmp_pd(magnitude(v), _mm256_set1_pd(0x1p-480), _CMP_LT_OQ);
                const auto zeros = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_EQ_OQ);
                unsafe = _mm256_or_pd(unsafe, _mm256_andnot_pd(zeros, small));
            }
            panel[j / 4][t] = v;
        }
    }
    return _mm256_movemask_pd(unsafe) == 0;
}

template <Real T>
bool update(const T* a, MatrixLanes<T>* sums, const Panel& panel, std::size_t n,
            std::size_t vectors) noexcept {
    // Normal products of nonzero operands >= 2^-480 have representable
    // residuals. Route smaller operands through the scalar product guard.
    if constexpr (std::same_as<T, double>) {
        for (std::size_t t = 0; t < n; ++t)
            if (a[t] != 0 && std::abs(a[t]) < 0x1p-480) return false;
    }
    std::size_t j = 0;
    for (; j + 1 < vectors; j += 2) {
        auto left = sums[j], right = sums[j + 1];
        for (std::size_t t = 0; t < n; ++t) {
            const auto x = _mm256_set1_pd(a[t]);
            left.accumulate(x, panel[j][t]);
            right.accumulate(x, panel[j + 1][t]);
        }
        sums[j] = left;
        sums[j + 1] = right;
    }
    if (j < vectors) {
        auto single = sums[j];
        for (std::size_t t = 0; t < n; ++t) single.accumulate(_mm256_set1_pd(a[t]), panel[j][t]);
        sums[j] = single;
    }
    return true;
}

} // namespace

template <Real T>
bool tile(MatrixView<T> a, MatrixView<T> b, std::span<T> result, std::size_t row, std::size_t col,
          std::size_t rows, std::size_t cols) {
    Panel panel;
    MatrixLanes<T> sums[rows_per_tile][groups]{};
    for (std::size_t k = 0; k < a.cols(); k += depth) {
        const auto n = std::min(depth, a.cols() - k);
        if (!pack(b, k, col, n, cols, panel)) return false;
        for (std::size_t i = 0; i < rows; ++i)
            if (!update(a.row(row + i).data() + k, sums[i], panel, n, (cols + 3) / 4)) return false;
    }
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; j += 4) {
            const auto width = std::min<std::size_t>(4, cols - j);
            sums[i][j / 4].unpack(a.cols(), width, [&](std::size_t l, double h, double lo, double e) {
                const auto cell = Accumulator<T>::bounded(h, lo, e);
                const auto c = col + j + l;
                result[(row + i) * b.cols() + c] =
                    cell.finish(a.cols(), [&](std::size_t k) { return std::pair{a(row + i, k), b(k, c)}; });
            });
        }
    }
    return true;
}

template bool tile(MatrixView<float>, MatrixView<float>, std::span<float>, std::size_t, std::size_t,
                   std::size_t, std::size_t);
template bool tile(MatrixView<double>, MatrixView<double>, std::span<double>, std::size_t, std::size_t,
                   std::size_t, std::size_t);

} // namespace radix::linalg::detail::simd
