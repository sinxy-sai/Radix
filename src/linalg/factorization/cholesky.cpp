#include "linalg/matrix_ops.hpp"
#include "exact_factor.hpp"
#include "kernels/cholesky.hpp"
#include "residual.hpp"
#include "linalg/structure.hpp"

namespace radix::linalg {

template <Real T> Matrix<T> cholesky(MatrixView<T> a) {
    auto result = detail::square_copy(a);
    const auto n = a.rows();
    const auto simd = backend::use_fma();
    const auto l = result.view();
    if (detail::diagonal(l)) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!(l(i, i) > 0)) throw LinAlgError("matrix is not positive definite");
            result(i, i) = std::sqrt(l(i, i));
        }
        return detail::cast_result<T>(std::move(result));
    }
    double peak = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(a(i, i) > 0)) throw LinAlgError("matrix is not positive definite");
        peak = std::max(peak, static_cast<double>(a(i, i)));
        for (auto j = i + 1; j < n; ++j) {
            if (a(i, j) != a(j, i)) throw LinAlgError("Cholesky requires a symmetric matrix");
            peak = std::max(peak, std::abs(static_cast<double>(a(i, j))));
        }
    }

#ifdef RADIX_HAS_FMA
    // Every term in a checked row has magnitude <= 4*peak. Revert to
    // independent dot products if the bound or its scale ever fails.
    const double entry_limit = 2 * std::sqrt(peak);
    const bool scaled = peak >= 0x1p-800 && peak <= 0x1p800 && n <= (1u << 20);
    double bias = simd && scaled ? 32 * static_cast<double>(n + 1) * peak : 0.;
#endif
    bool reviewed = false;
    for (std::size_t k = 0; k < n; ++k) {
        const auto row = l.row(k).first(k);
        const auto r = detail::residual(a(k, k), row, row, simd);
        if (!reviewed && r <= a(k, k) * 0x1p-30) {
            constexpr auto limit = detail::ExactFactor::limit;
            if (n <= limit) return detail::exact_cholesky(a);
            const auto groups = detail::small_components(a, limit);
            if (!groups.empty()) {
                Matrix<T> exact(n, n);
                for (const auto& group : groups) {
                    const auto block = detail::principal_block(a, group);
                    const auto factor = detail::exact_cholesky(block.view());
                    for (std::size_t i = 0; i < group.size(); ++i)
                        for (std::size_t j = 0; j <= i; ++j) exact(group[i], group[j]) = factor(i, j);
                }
                return exact;
            }
            if (!detail::positive_pairs(a)) throw LinAlgError("matrix is not positive definite");
            reviewed = true;
        }
        if (!(r > 0)) throw LinAlgError("matrix is not positive definite");
        const double pivot = std::sqrt(r);
        result(k, k) = pivot;

        // While constructing L, store L^T in the upper triangle. The
        // current row and all prior rows are then contiguous in memory.
        auto j = k + 1;
#ifdef RADIX_HAS_FMA
        if (bias && j + 4 <= n) j = detail::cholesky_row(result.data(), n, k, bias);
#endif
        for (; j < n; ++j) {
            const auto other = l.row(j).first(k);
            result(k, j) = detail::residual(a(k, j), row, other, simd) / pivot;
        }
        for (auto i = k + 1; i < n; ++i) {
            const auto v = result(k, i);
            result(i, k) = v;
#ifdef RADIX_HAS_FMA
            if (!(std::abs(v) <= entry_limit)) bias = 0.;
#endif
        }
    }
    for (std::size_t i = 0; i < n; ++i) std::fill_n(result.data() + i * n + i + 1, n - i - 1, 0.);
    return detail::cast_result<T>(std::move(result));
}

template Matrix<float> cholesky(MatrixView<float>);
template Matrix<double> cholesky(MatrixView<double>);

} // namespace radix::linalg
