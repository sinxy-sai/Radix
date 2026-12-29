#include "linalg/matrix_ops.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/backend/simd/transpose4.hpp"

namespace radix::linalg::detail::simd {
using namespace backend::simd;

template <bool LU, Real T>
static bool copy_rows(MatrixView<T> src, double* out, double* work, double* peaks) noexcept {
    const bool packed = !LU && src.row_stride() == src.cols();
    const std::size_t rows = packed ? 1 : src.rows();
    const std::size_t cols = packed ? src.storage().size() : src.cols();
    const auto limit = splat(std::numeric_limits<double>::max());
    auto invalid = splat(0.);
    for (std::size_t i = 0; i < rows; ++i) {
        const T* const row = src.storage().data() + i * src.row_stride();
        auto peak = splat(0.);
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            const auto x = unaligned(row + j);
            invalid = _mm256_or_pd(invalid, _mm256_cmp_pd(absolute(x), limit, _CMP_NLE_UQ));
            write_unaligned(out + j, x);
            if constexpr (LU) {
                write_unaligned(work + j, x);
                peak = greater(peak, absolute(x));
            }
        }
        double maximum = 0.;
        if constexpr (LU) maximum = peak_lane(peak);
        for (; j < cols; ++j) {
            if (!std::isfinite(row[j])) return false;
            out[j] = row[j];
            if constexpr (LU) {
                work[j] = row[j];
                maximum = std::max(maximum, std::abs(double(row[j])));
            }
        }
        if constexpr (LU) {
            work += cols;
            peaks[i] = maximum;
        }
        out += cols;
    }
    return !_mm256_movemask_pd(invalid);
}
template <Real T> bool copy_finite256(MatrixView<T> src, double* out) noexcept {
    return copy_rows<false>(src, out, nullptr, nullptr);
}
template bool copy_finite256(MatrixView<float>, double*) noexcept;
template bool copy_finite256(MatrixView<double>, double*) noexcept;

template <Real T> bool prepare_lu256(MatrixView<T> src, double* out, double* work, double* peaks) noexcept {
    return copy_rows<true>(src, out, work, peaks);
}
template bool prepare_lu256(MatrixView<float>, double*, double*, double*) noexcept;
template bool prepare_lu256(MatrixView<double>, double*, double*, double*) noexcept;

bool weak_diagonal256(MatrixView<double> a, const double* peaks, const std::size_t* permutation) {
    const auto n = a.rows();
    const auto limit = splat(std::numeric_limits<double>::max());
    auto invalid = splat(0.);
    bool weak = false;
    for (std::size_t i = 0; i < n; ++i) {
        const auto* row = a.row(i).data();
        auto peak = splat(peaks[permutation[i]]);
        auto j = i;
        for (; j + 4 <= n; j += 4) {
            const auto x = absolute(unaligned(row + j));
            invalid = _mm256_or_pd(invalid, _mm256_cmp_pd(x, limit, _CMP_NLE_UQ));
            peak = greater(peak, x);
        }
        auto maximum = peak_lane(peak);
        for (; j < n; ++j) {
            if (!std::isfinite(row[j])) throw LinAlgError("overflow during LU factorization");
            maximum = std::max(maximum, std::abs(row[j]));
        }
        weak |= std::abs(row[i]) <= maximum * 0x1p-30;
    }
    if (_mm256_movemask_pd(invalid)) throw LinAlgError("overflow during LU factorization");
    return weak;
}

// Read both triangles in contiguous runs. A 4x4 transpose turns
// symmetry into four vector comparisons without a gather.
double symmetric_off_diagonal256(MatrixView<double> a) noexcept {
    const auto n = a.rows();
    const auto ld = a.row_stride();
    auto peak = splat(0.);
    auto mismatch = splat(0.);
    double edge = 0.;
    std::size_t i = 0;
    for (; i < n; i += 4) {
        std::size_t j = 0;
        if (i + 4 <= n) {
            for (; j < i; j += 4) {
                const auto t = Columns4::load(a.row(j).data() + i, ld);
                const auto update = [&](const double* src, V other) {
                    const V v = unaligned(src);
                    mismatch = _mm256_or_pd(mismatch, _mm256_cmp_pd(v, other, _CMP_NEQ_UQ));
                    peak = greater(peak, absolute(v));
                };
                update(a.row(i).data() + j, t.a);
                update(a.row(i + 1).data() + j, t.b);
                update(a.row(i + 2).data() + j, t.c);
                update(a.row(i + 3).data() + j, t.d);
            }
        }
        for (std::size_t r = i; r < std::min(i + 4, n); ++r)
            for (auto c = j; c < r; ++c) {
                if (a(r, c) != a(c, r)) return -1.;
                edge = std::max(edge, std::abs(a(r, c)));
            }
    }
    return _mm256_movemask_pd(mismatch) ? -1. : std::max(edge, peak_lane(peak));
}

} // namespace radix::linalg::detail::simd
